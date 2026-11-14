"""Our image autoencoder on the full 720x416 InfiniteTalk frame (own/ae.py + own/ae_gan.py in one).

    python ae.py base --hours 6          # encoder + decoder from scratch: L1 (eyes/mouth x4) + LPIPS + small KL
                                         #   -> models/ae_base.pt (best val PSNR), ae_base_last.pt
    python ae.py base --color-aug 0.8 --name ae_base_caug   # random colours (hue, saturation, brightness, gains):
                                         #   the AE cannot learn the palettes of its characters by heart
    python ae.py base --color-latent 32 --name ae_base_clat  # colour split off: the shape encoder always sees random
                                         #   colours, a small colour encoder (ColorEnc) gives the palette from
                                         #   another frame, the decoder gets it through FiLM
    python ae.py gan --hours 4           # decoder only, + hinge GAN (two patch discriminators); encoder frozen,
                                         #   so latents made after `base` stay valid -> models/ae_gan.pt (best LPIPS)
Both resume from their *_last.pt (also the time already spent) when restarted.
Decoder: (z_t, z_t+1, phase) -> one of the 4 frames from keyframe 4t; the model runs at 5 latents/s.
"""
import argparse
import math
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from config import endless, CHARS, MODELS, NPH, REGIONS, SIZE, SIZES, WIN, Clock, H, W, frames_path, logger, px, videos
from nets import ColorEnc, Decoder, Disc, Encoder, expand_phases, expand_window

P = WIN // 2                    # frames the encoder sees on each side of the keyframe
T = NPH + 2 * P + 1             # frames of one sample: key-P .. key+NPH+P


def n_frames(v):
    return v["frames"] * NPH // 4   # index.json counts the 20 fps frames


def read_frames(path, start, n):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    fr = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return fr


class Clips(IterableDataset):
    """Endless (character, frames 4t..4t+4): reads a run of 41 frames per opened video (10 samples)."""

    def __init__(self, vids, seed=0):
        self.vids, self.seed = vids, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        cv2.setNumThreads(1)
        while True:
            v = rng.choice(self.vids)
            run = 10 * NPH + 2 * P + 1
            start = rng.randrange(1, max(2, (n_frames(v) - run) // NPH)) * NPH
            fr = read_frames(frames_path(v), start - P, run)
            for k in range(0, len(fr) - T + 1, NPH):
                yield CHARS.index(v["character"]), torch.from_numpy(np.stack(fr[k:k + T])).permute(0, 3, 1, 2)


def weight_map():
    """Per-character pixel weights: 1 everywhere, eyes and mouth 4."""
    maps = []
    for ch in CHARS:
        m = np.ones((H, W), np.float32)
        for k in ("eyes", "mouth"):
            y0, y1, x0, x1 = px(REGIONS[ch][k])
            m[y0:y1, x0:x1] = 4
        maps.append(m)
    return torch.from_numpy(np.stack(maps))[:, None]


def color_jitter(x, p):
    """Same random colour change on all frames of a sample, with probability p: hue rotation (any angle),
    saturation 0.3-1.5, brightness 0.7-1.3, per-channel gain 0.85-1.15. x [B,T,3,H,W] in 0..1."""
    B, dev = x.shape[0], x.device
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    Ti = torch.linalg.inv(T)
    th = torch.rand(B, device=dev) * 2 * math.pi
    sat = 0.3 + 1.2 * torch.rand(B, device=dev)
    c, s_ = torch.cos(th) * sat, torch.sin(th) * sat
    R = torch.zeros(B, 3, 3, device=dev)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = c, -s_, s_, c
    M = Ti @ R @ T
    M = M * (0.7 + 0.6 * torch.rand(B, 1, 1, device=dev)) * (0.85 + 0.3 * torch.rand(B, 3, 1, device=dev))
    on = (torch.rand(B, device=dev) < p).float()[:, None, None]
    M = on * M + (1 - on) * torch.eye(3, device=dev)
    return torch.einsum("bij,btjhw->btihw", M, x).clamp(0, 1)


def val_clips(n=32):
    out, rng = [], random.Random(1)
    for v in videos("val")[:n]:
        fr = read_frames(frames_path(v), rng.randrange(1, max(2, (n_frames(v) - T) // NPH)) * NPH - P, T)
        if len(fr) == T:
            out.append(torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("base", "gan"))
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="base 3e-4, gan 5e-5")
    ap.add_argument("--kl", type=float, default=1e-4)
    ap.add_argument("--lpips", type=float, default=None, help="base 0.5, gan 1.0")
    ap.add_argument("--gan", type=float, default=0.1)
    ap.add_argument("--gan-start", type=int, default=2000)
    ap.add_argument("--eval-every", type=float, default=1800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--color-aug", type=float, default=0.0, help="probability of a random colour change per sample")
    ap.add_argument("--init", default="", help="start from this AE checkpoint (one-frame encoder / other phase count are expanded)")
    ap.add_argument("--name", default="", help="checkpoint / log name (default ae_<phase>)")
    ap.add_argument("--color-latent", type=int, default=0, help="size of the colour code (0 = none; base only)")
    a = ap.parse_args()
    base = a.phase == "base"
    lr0 = a.lr or (3e-4 if base else 5e-5)
    w_lp = a.lpips if a.lpips is not None else (0.5 if base else 1.0)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    name = a.name or f"ae_{a.phase}"
    say = logger(name)
    MODELS.mkdir(parents=True, exist_ok=True)
    cfg = dict(SIZES[SIZE])
    cdim = a.color_latent
    if cdim:
        assert base, "--color-latent: base only"
        cfg["cdim"] = cdim
    cfg["nph"], cfg["win"] = NPH, WIN
    enc, dec = Encoder(win=WIN).to(dev), Decoder(cfg["dec"], cdim, nph=NPH).to(dev)
    if a.init:
        s = torch.load(a.init, map_location=dev)
        enc.load_state_dict(expand_window(s["enc"], WIN)), dec.load_state_dict(expand_phases(s["dec"], NPH))
    cenc = ColorEnc(cdim).to(dev) if cdim else None
    ds = [Disc(half=False).to(dev), Disc(half=True).to(dev)]
    last = MODELS / f"{name}_last.pt"
    elapsed, step = 0.0, 0
    best = 0.0 if base else 1e9
    if base:
        params = list(enc.parameters()) + list(dec.parameters()) + (list(cenc.parameters()) if cdim else [])
        opt = torch.optim.AdamW(params, lr=lr0, weight_decay=0.01, betas=(0.9, 0.99))
    else:
        s = torch.load(MODELS / "ae_base.pt", map_location=dev)
        enc.load_state_dict(s["enc"]), dec.load_state_dict(s["dec"])
        enc.eval().requires_grad_(False)
        params = list(dec.parameters())
        opt = torch.optim.AdamW(params, lr=lr0, weight_decay=0.0, betas=(0.5, 0.99))
    opt_d = torch.optim.AdamW([p for d in ds for p in d.parameters()], lr=2e-4, betas=(0.5, 0.99))
    if last.exists():
        s = torch.load(last, map_location=dev)
        enc.load_state_dict(s["enc"]), dec.load_state_dict(s["dec"]), opt.load_state_dict(s["opt"])
        if cdim:
            cenc.load_state_dict(s["cenc"])
        if "disc" in s:
            for d, sd in zip(ds, s["disc"]):
                d.load_state_dict(sd)
            opt_d.load_state_dict(s["opt_d"])
        step, best, elapsed = s["step"], s["best"], s["elapsed"]
        say(f"nastavljam od koraka {step} ({elapsed / 3600:.2f} h)")
    say(f"veličina {SIZE}: enkoder {sum(p.numel() for p in enc.parameters()) / 1e6:.1f} M, "
        f"dekoder {sum(p.numel() for p in dec.parameters()) / 1e6:.2f} M parametara (širina {cfg['dec']})")
    import lpips
    perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    wmap = weight_map().to(dev)
    train = videos("train")
    say(f"snimaka: trening {len(train)}, validacija {len(videos('val'))}")
    dl = endless(DataLoader(Clips(train, seed=0 if base else 11), batch_size=a.bs, num_workers=a.workers,
                         pin_memory=True, prefetch_factor=4))
    val = val_clips()

    def save(path, extra=None):
        st = dict(enc=enc.state_dict(), dec=dec.state_dict(), cfg=cfg, size=SIZE, step=step)
        if cdim:
            st["cenc"] = cenc.state_dict()
        st.update(extra or {})
        torch.save(st, path)

    @torch.no_grad()
    def evaluate():
        dec.eval(), enc.eval()
        if cdim:
            cenc.eval()
        ps, lps = [], []
        for clip in val:
            x = clip.to(dev).float()[None] / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mu, _ = enc(torch.cat([x[:, :WIN].flatten(1, 2), x[:, NPH:NPH + WIN].flatten(1, 2)]))
                col = cenc(x[:, 2]).float().repeat(NPH, 1) if cdim else None
                out = dec(mu[:1].repeat(NPH, 1, 1, 1), mu[1:].repeat(NPH, 1, 1, 1), torch.arange(NPH, device=dev), col).float()
            tgt = x[0, P:P + NPH]
            ps += (10 * torch.log10(1 / ((out - tgt) ** 2).mean((1, 2, 3)))).tolist()
            lps += perc(out * 2 - 1, tgt * 2 - 1).flatten().tolist()
        dec.train()
        if base:
            enc.train()
        if cdim:
            cenc.train()
        return float(np.mean(ps)), float(np.mean(lps))

    if not base and step == 0:
        p0, l0 = evaluate()
        best = l0
        say(f"polazno (ae_base): val PSNR {p0:.2f} dB, LPIPS {l0:.4f}")
        save(MODELS / f"{name}.pt", dict(psnr=p0, lpips=l0))     # if the GAN never beats it, the base decoder stays
    clock, t_eval, hist = Clock(a.hours, elapsed), time.time(), []
    while clock.running():
        lr = lr0 * min(1, (step + 1) / 1000) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * clock.frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        chars, clip = next(dl)
        x = clip.to(dev, non_blocking=True).float() / 255
        if a.color_aug:
            x = color_jitter(x, a.color_aug)
        xs = color_jitter(x, 1.0) if cdim else x      # colour code: the shape encoder never sees the true colours
        B = x.shape[0]
        gan_on = not base and step >= a.gan_start
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.set_grad_enabled(base):
                mu, logvar = enc(torch.cat([xs[:, :WIN].flatten(1, 2), xs[:, NPH:NPH + WIN].flatten(1, 2)]))
            mu, logvar = mu.float(), logvar.float()
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).mean()
            phase = torch.randint(0, NPH, (B,), device=dev)
            tgt = x[torch.arange(B, device=dev), P + phase]
            col = cenc(x[:, 2]).float() if cdim else None     # palette from another frame of the same clip
            out = dec(z[:B], z[B:], phase, col).float()
            l1 = ((out - tgt).abs() * wmap[chars.to(dev)]).mean()
            lp = perc(out * 2 - 1, tgt * 2 - 1).mean()
            lg = sum(-d(out).mean() for d in ds) if gan_on else torch.zeros((), device=dev)
            loss = l1 + w_lp * lp + (a.kl * kl if base else 0) + a.gan * lg
        if not torch.isfinite(loss):
            say("GREŠKA: gubitak nije konačan; prekidam")
            raise SystemExit(1)
        if base or gan_on or step >= 200:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        ld = torch.zeros(())
        if not base:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld = sum(torch.relu(1 - d(tgt)).mean() + torch.relu(1 + d(out.detach())).mean() for d in ds)
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            opt_d.step()
        step += 1
        hist.append((l1.item(), lp.item(), kl.item(), float(lg), float(ld)))
        if step % 200 == 0:
            m = np.mean(hist, 0)
            hist = []
            say(f"korak {step:6d}  {clock.elapsed / 3600:.2f} h  lr {lr:.1e}  L1 {m[0]:.4f}  LPIPS {m[1]:.4f}  KL {m[2]:.2f}"
                + (f"  G {m[3]:.3f}  D {m[4]:.3f}" if not base else ""))
        if time.time() - t_eval > a.eval_every or not clock.running():
            t_eval = time.time()
            p, lpv = evaluate()
            if not np.isfinite(p):
                say("GREŠKA: validacija nije konačna; prekidam")
                raise SystemExit(1)
            better = p > best if base else lpv < best
            say(f"  val PSNR {p:.2f} dB  LPIPS {lpv:.4f}" + ("  <- najbolje, sačuvano" if better else ""))
            if better:
                best = p if base else lpv
                save(MODELS / f"{name}.pt", dict(psnr=p, lpips=lpv))
            save(last, dict(opt=opt.state_dict(), best=best, elapsed=clock.elapsed, psnr=p, lpips=lpv,
                            disc=[d.state_dict() for d in ds], opt_d=opt_d.state_dict()))
    say(f"kraj: korak {step}, najbolje {'PSNR' if base else 'LPIPS'} {best:.4f}")


if __name__ == "__main__":
    main()
