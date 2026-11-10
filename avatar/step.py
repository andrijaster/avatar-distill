"""Our `step` (history of latents + speech -> next latent), round 1: latent L1 only (from own/step.py).

    python step.py --hours 6                 # -> models/step.pt (best free-running val error), step_last.pt
Input: last HIST normalised latents [8,16,90,52], the latent's Whisper features [40,384], the character.
Loss: L1, mouth rows x4; noise on the history; trained through UNROLL of its own predictions so it stays
stable when it runs on its own (live). Resumes from step_last.pt.
"""
import argparse
import math
import random
import sys
import time

import numpy as np
import torch

from config import CHARS, DATA, FEAT, HIST, LAT, LC, LH, LW, MODELS, REGIONS, SIZE, SIZES, Clock, logger, videos
from nets import make_step


def load_split(split, max_videos=None):
    """[(char index, z [n,16,90,52] f16 memmap, feat [n,40,384] f16 memmap)]."""
    out = []
    for v in videos(split)[:max_videos]:
        zf, ff = LAT / f"{v['id']}.npy", FEAT / f"{v['id']}.npy"
        if zf.exists() and ff.exists():
            z, f = np.load(zf, mmap_mode="r"), np.load(ff, mmap_mode="r")
            n = min(len(z), len(f))
            if n > HIST + 8:
                out.append((CHARS.index(v["character"]), z[:n], f[:n]))
    return out


def latent_weight(dev, w_mouth, w_eye=1.0):
    w = torch.ones(len(CHARS), 1, LH, LW, device=dev)
    for ci, ch in enumerate(CHARS):
        if w_eye != 1.0:
            r0, r1, c0, c1 = REGIONS[ch]["eyes"]
            w[ci, :, r0:r1, c0:c1] = w_eye
        r0, r1, c0, c1 = REGIONS[ch]["mouth_loss"]
        w[ci, :, r0:r1, c0:c1] = w_mouth
    return w


class Stats:
    def __init__(self, dev):
        st = np.load(DATA / "lat_stats.npz")
        self.mu = torch.from_numpy(st["mean"]).to(dev)[None, :, None, None]
        self.sd = torch.from_numpy(st["std"]).to(dev)[None, :, None, None]
        self.canon = torch.from_numpy(st["canon"]).to(dev)               # raw, [n_chars,16,90,52]
        self.canon_np = st["canon"]

    def norm(self, z):
        return (z - self.mu) / self.sd

    def raw(self, zn):
        return zn * self.sd + self.mu


@torch.no_grad()
def free_run_error(model, val, st, n_roll=150, noise_dim=0, n_videos=16):
    """Mean L1 of the model running on its own from the canon latent, vs the true latents (normalised)."""
    model.eval()
    dev = st.mu.device
    fr = []
    for ci, z, f in val[:n_videos]:
        zz = st.norm(torch.from_numpy(np.asarray(z[:n_roll], np.float32)).to(dev))
        ff = torch.from_numpy(np.asarray(f[:n_roll], np.float32)).to(dev)
        own = st.norm(st.canon[ci:ci + 1]).repeat(HIST, 1, 1, 1)
        c = torch.tensor([ci], device=dev)
        eps = torch.randn(1, noise_dim, device=dev) if noise_dim else None
        for j in range(len(zz)):
            if noise_dim:
                eps = 0.9 * eps + 0.436 * torch.randn_like(eps)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(own[None], ff[j:j + 1], c, eps).float()[0]
            fr.append((p - zz[j]).abs().mean().item())
            own = torch.cat([own[1:], p[None]])
    model.train()
    return float(np.mean(fr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--mouth-weight", type=float, default=4.0)
    ap.add_argument("--eval-every", type=float, default=1200)
    ap.add_argument("--name", default="step", help="models/<name>.pt, <name>_last.pt, logs/<name>.log")
    ap.add_argument("--init", default="", help="start from this step checkpoint (fine-tune), e.g. models/step.pt")
    ap.add_argument("--feat-dim", type=int, default=384, help="> 384: extra conditioning channels in the features (AV_FEAT)")
    ap.add_argument("--eye-weight", type=float, default=1.0, help="latent L1 weight of the eye box")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    say = logger(a.name)
    cfg = dict(SIZES[SIZE], feat_dim=a.feat_dim) if a.feat_dim != 384 else SIZES[SIZE]
    train, val = load_split("train"), load_split("val")
    st = Stats(dev)
    say(f"snimaka: trening {len(train)} ({sum(len(z) for _, z, _ in train) / 5 / 3600:.1f} h), validacija {len(val)}")
    weight = latent_weight(dev, a.mouth_weight, a.eye_weight)
    model = make_step(cfg).to(dev)
    say(f"step ({SIZE}, širine {cfg['step']}): {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parametara")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.99))
    last = MODELS / f"{a.name}_last.pt"
    step, best, elapsed = 0, 1e9, 0.0
    if last.exists():
        s = torch.load(last, map_location=dev)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        step, best, elapsed = s["step"], s["best"], s["elapsed"]
        say(f"nastavljam od koraka {step} ({elapsed / 3600:.2f} h)")
    elif a.init:
        from nets import load_expand
        miss = load_expand(model, torch.load(a.init, map_location=dev)["model"])
        say(f"start od {a.init}; novo: {miss.missing_keys}")
    K = a.unroll
    rng = random.Random(0)

    def batch():
        hs, fs, cs = [], [], []
        for _ in range(a.bs):
            ci, z, f = train[rng.randrange(len(train))]
            j = rng.randrange(0, len(z) - K)
            lo = j - HIST
            h = np.asarray(z[max(lo, 0):j + K], np.float32)
            if lo < 0:                                                 # before the video: canon, as live
                h = np.concatenate([np.repeat(st.canon_np[ci:ci + 1], -lo, 0), h])
            hs.append(h)
            fs.append(np.asarray(f[j:j + K], np.float32))
            cs.append(ci)
        x = st.norm(torch.from_numpy(np.stack(hs)).to(dev).flatten(0, 1)).view(a.bs, HIST + K, LC, LH, LW)
        return x, torch.from_numpy(np.stack(fs)).to(dev), torch.tensor(cs, device=dev)

    if step == 0:
        say(f"polazno: val slobodno {free_run_error(model, val, st):.4f}")
    clock, t_eval, hist_l, bad = Clock(a.hours, elapsed), time.time(), [], 0
    while clock.running():
        lr = a.lr * min(1, (step + 1) / 1000) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * clock.frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, f, c = batch()
        hist = x[:, :HIST] + a.noise * torch.randn_like(x[:, :HIST])
        loss = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(K):
                pred = model(hist, f[:, k], c).float()
                loss = loss + ((pred - x[:, HIST + k]).abs() * weight[c]).mean() / K
                hist = torch.cat([hist[:, 1:], pred[:, None]], 1)
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 20:
                say(f"GREŠKA: gubitak nije konačan {bad} puta zaredom (korak {step}); prekidam")
                sys.exit(1)
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        hist_l.append(loss.item())
        if step % 200 == 0:
            say(f"korak {step:6d}  {clock.elapsed / 3600:.2f} h  lr {lr:.1e}  gubitak {np.mean(hist_l):.4f}")
            hist_l = []
        if time.time() - t_eval > a.eval_every or not clock.running():
            t_eval = time.time()
            e = free_run_error(model, val, st)
            if not np.isfinite(e):
                say("GREŠKA: validacija nije konačna; prekidam")
                sys.exit(1)
            say(f"  val slobodno {e:.4f}" + ("  <- najbolje, sačuvano" if e < best else ""))
            state = dict(model=model.state_dict(), cfg=cfg, size=SIZE, noise_dim=0, step=step, free=e)
            if e < best:
                best = e
                torch.save(state, MODELS / f"{a.name}.pt")
            torch.save(dict(state, opt=opt.state_dict(), best=best, elapsed=clock.elapsed), last)
    say(f"kraj: korak {step}, najbolje slobodno {best:.4f}")


if __name__ == "__main__":
    main()
