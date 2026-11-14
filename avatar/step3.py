"""Round 2 of `step` (own/step3.py recipe, InfiniteTalk frame): sharp, lively, in sync.
On top of the latent L1 (mouth x4) the predicted latents are decoded (frozen GAN decoder) and judged:
  * pixel L1 (eyes / mouth x3) + LPIPS against the true frames;
  * GAN: full frame (half size), the whole head at full size (hair, Milica's buns, ears), eyes, mouth;
  * sync: our SyncNet (frozen) must pick the decoded mouth's own audio among the batch's audio;
  * --noise-dim: slowly varying AR(1) noise input, so the model picks one sharp outcome, not the average.

    python step3.py --init models/step.pt --tag A --hours 8 [--sync 0.1] [--lr 4e-5]
-> models/step3_<tag>.pt (best free-running val error), step3_<tag>_last.pt (every check; resumes from it)
"""
import argparse
import json
import math
import random
import sys
import time

import cv2
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from config import CHARS, FEAT, HIST, LAT, LC, LH, LW, MODELS, REGIONS, SR, Clock, H, W, audio_path, frames_path, logger, px, videos
from config import NPH, endless
from audio import WhisperFeat
from nets import A_AFTER, A_BEFORE, A_LEN, NF, Decoder, Disc, SyncNet, load_expand, make_step
from step import Stats, free_run_error, latent_weight, load_split
from ddp import Dist

HEAD = (19, 57, 4, 48)          # latent box around the whole head incl. buns and ears (both characters)
from config import DATA as _DATA  # noqa: E402
PHON = _DATA / "phon"           # phon_prep.py: p/b/m and "a" labels per frame, mouth-area stats
VB = (168, 384, 80, 48)         # viseme mouth box (x, y, w, h), as visemes.py / phon_prep.py


def dark_area(img, ref):
    """Soft share of the mouth box that is the dark inside of the mouth. img, ref [N,3,48,80] in 0..1; the skin
    brightness comes from the real frame (ref), so the threshold is the same one visemes.py measures with."""
    w = torch.tensor([0.299, 0.587, 0.114], device=img.device)[None, :, None, None]
    lum, lref = (img * w).sum(1), (ref * w).sum(1)
    skin = lref.flatten(1).median(1).values[:, None, None]
    return torch.sigmoid((0.5 * skin - lum) / 0.02).mean((1, 2))


def boxes(ch):
    r = REGIONS[ch]
    return dict(eye=px(r["eyes"]), mouth=px(r["mouth"]), head=px(r.get("head", HEAD)))


class Samples(IterableDataset):
    """(char, latents j-HIST..j+K-1, features j..j+K-1, phases [K], frames 4(j-1+k)+phase_k [K,3,H,W],
    audio from frame 4(j-1) - A_BEFORE, covering the 4K frames + context)."""

    def __init__(self, K, seed, viseme=False, focus=0.5, char_w=None, pairs=False):
        """pairs: also yield the frame right after each one ([K,3,H,W]), for a temporal (anti-flicker) loss;
        the last phase is then never 3, so the next frame still lies between the K+1 latents."""
        self.K, self.seed, self.viseme, self.focus, self.pairs = K, seed, viseme, focus, pairs
        self.char_w = char_w or {}

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 1000 + int(time.time()))
        cv2.setNumThreads(1)
        from config import DATA
        canon = np.load(DATA / "lat_stats.npz")["canon"]
        vids = [v for v in videos("train") if (LAT / f"{v['id']}.npy").exists() and (FEAT / f"{v['id']}.npy").exists()]
        K = self.K
        a_len = int((4 * K * 0.05 + A_BEFORE + A_AFTER) * SR)
        wts = [self.char_w.get(v["character"], 1.0) for v in vids]
        while True:
            v = rng.choices(vids, weights=wts)[0]
            ci = CHARS.index(v["character"])
            z, f = np.load(LAT / f"{v['id']}.npy", mmap_mode="r"), np.load(FEAT / f"{v['id']}.npy", mmap_mode="r")
            n = min(len(z), len(f))
            if n < K + 4:
                continue
            j = rng.randrange(2, n - K)
            ph = [rng.randrange(NPH) for _ in range(K)]
            if self.pairs:
                ph[-1] = rng.randrange(NPH - 1)
            lab = None
            if self.viseme:
                lab = np.load(PHON / f"{v['id']}.npz")
                r = rng.random()                                   # centre some samples on a p/b/m or an "a" frame
                pick = lab["bil"] if r < self.focus * 0.7 else lab["opn"] if r < self.focus else None
                if pick is not None and pick.any():
                    fs = np.flatnonzero(pick)
                    fstar = int(fs[rng.randrange(len(fs))])
                    k_ = rng.randrange(K)
                    j_ = fstar // 4 - k_ + 1
                    if 2 <= j_ < n - K:
                        j, ph[k_] = j_, fstar % 4
            s0 = int((4 * (j - 1) * 0.05 - A_BEFORE) * SR)
            ap = str(audio_path(v))
            if s0 < 0 or s0 + a_len > sf.info(ap).frames:
                continue
            lo = j - HIST
            h = np.asarray(z[max(lo, 0):j + K], np.float32)
            if lo < 0:
                h = np.concatenate([np.repeat(canon[ci:ci + 1], -lo, 0), h])
            cap = cv2.VideoCapture(str(frames_path(v)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, NPH * (j - 1))
            fr = []
            for _ in range(NPH * K):
                ok, im = cap.read()
                if not ok:
                    break
                fr.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(fr) < NPH * K:
                continue
            frames = np.stack([fr[NPH * k + ph[k]] for k in range(K)])
            audio = sf.read(ap, start=s0, frames=a_len, dtype="float32")[0]
            fidx = [4 * (j - 1 + k) + ph[k] for k in range(K)]
            if lab is not None:
                vis = np.array([[lab["bil"][i] if i < len(lab["bil"]) else 0 for i in fidx],
                                [lab["opn"][i] if i < len(lab["opn"]) else 0 for i in fidx]], np.float32)
            else:
                vis = np.zeros((2, K), np.float32)
            out = (ci, torch.from_numpy(h), torch.from_numpy(np.asarray(f[j:j + K], np.float32)), torch.tensor(ph),
                   torch.from_numpy(frames).permute(0, 3, 1, 2), torch.from_numpy(audio), torch.from_numpy(vis))
            if self.pairs:
                nxt = np.stack([fr[NPH * k + ph[k] + 1] for k in range(K)])
                out = out + (torch.from_numpy(nxt).permute(0, 3, 1, 2),)
            yield out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(MODELS / "step.pt"))
    ap.add_argument("--ae", default=str(MODELS / "ae_gan.pt"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--unroll", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--noise-dim", type=int, default=64)
    ap.add_argument("--lpips", type=float, default=1.0)
    ap.add_argument("--gan", type=float, default=0.05)
    ap.add_argument("--gan-local", type=float, default=0.05)
    ap.add_argument("--gan-head", type=float, default=0.05)
    ap.add_argument("--sync", type=float, default=0.1)
    ap.add_argument("--viseme", type=float, default=0.0, help="weight of the p/b/m-closed / a-open loss (variant C); 0 = off")
    ap.add_argument("--open", type=float, default=0.0,
                    help="weight of the per-frame mouth-opening loss: |dark inside of our mouth - teacher's| on every frame (variant G)")
    ap.add_argument("--char-w", nargs="*", default=[], help="sampling weight per character, e.g. anna=2")
    ap.add_argument("--mouth-px", type=float, default=3.0, help="pixel-loss weight in the mouth box (eyes 3, rest 1)")
    ap.add_argument("--lpips-mouth", type=float, default=0.0, help="LPIPS on the 2x-upscaled mouth crop")
    ap.add_argument("--vis-focus", type=float, default=0.5, help="share of samples centred on a labelled p/b/m or a frame")
    ap.add_argument("--d-warmup", type=int, default=1000, help="steps where only the discriminators learn")
    ap.add_argument("--eval-every", type=float, default=1800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--anchor", action="store_true",
                    help="the character's reference latent as an extra input (against drift); new input weights start at 0")
    ap.add_argument("--gan-dino", choices=("", "small", "base"), default="",
                    help="add discriminators on frozen DINOv3 features (ddisc.py): mouth box 2x and head box")
    ap.add_argument("--gan-dino-mouth", type=float, default=0.15)
    ap.add_argument("--gan-dino-head", type=float, default=0.0)
    ap.add_argument("--local-res", choices=("full", "half"), default="full",
                    help="eye / mouth discriminators at full or half resolution (own/ used half)")
    a = ap.parse_args()
    d_ = Dist()                                 # torchrun: one process per GPU, gradients averaged
    dev = d_.dev
    torch.manual_seed(1234)                     # same initial weights on every GPU (then broadcast anyway)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    name = f"step3_{a.tag}"
    say = logger(name) if d_.main else (lambda s: None)
    st = Stats(dev)
    ck = torch.load(a.init, map_location=dev)
    cfg = dict(ck["cfg"], anchor=True) if a.anchor else ck["cfg"]
    model = make_step(cfg, a.noise_dim).to(dev)
    miss = load_expand(model, ck["model"])
    if model.anchor and "ref" not in ck["model"]:
        model.ref.copy_(st.norm(st.canon))
    dck = torch.load(a.ae, map_location=dev)
    nref = dck["cfg"].get("nref", 0)            # decoder with the character's still image (dec_ft.py --ref)
    dec = Decoder(dck["cfg"]["dec"], nref=nref, nph=dck["cfg"].get("nph", 4)).to(dev).eval().requires_grad_(False)
    dec.load_state_dict(dck["dec"])
    sync = SyncNet().to(dev).eval().requires_grad_(False)
    sync.load_state_dict(torch.load(MODELS / "syncnet.pt", map_location=dev))
    front = WhisperFeat().to(dev).eval()
    lh = a.local_res == "half"
    discs = dict(full=Disc(half=True), head=Disc(half=False), eye=Disc(half=lh), mouth=Disc(half=lh))
    if a.gan_dino:
        from ddisc import DinoDisc, backbone
        bb = backbone(a.gan_dino).to(dev)
        discs["dmouth"] = DinoDisc(bb)
        if a.gan_dino_head:
            discs["dhead"] = DinoDisc(bb)
    for d in discs.values():
        d.to(dev)
    import lpips
    perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    d_.broadcast_params(model, *discs.values())
    opt_g = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.5, 0.99))
    opt_d = torch.optim.AdamW([p for d in discs.values() for p in d.parameters()], lr=2e-4, betas=(0.5, 0.99))
    last = MODELS / f"{name}_last.pt"
    step, elapsed = 0, 0.0
    if last.exists():
        s = torch.load(last, map_location=dev)
        model.load_state_dict(s["model"]), opt_g.load_state_dict(s["opt"]), opt_d.load_state_dict(s["opt_d"])
        for k, d in discs.items():
            d.load_state_dict(s["disc"][k])
        step, elapsed, best = s["step"], s["elapsed"], s["best"]
        say(f"nastavljam od koraka {step} ({elapsed / 3600:.2f} h)")
    else:
        say(f"start {a.init}; novi slojevi: {miss.missing_keys}; dekoder {a.ae} (slika lika {nref > 0}); sync {a.sync}, lr {a.lr}"
            f"; DINOv3 {a.gan_dino or '-'} usta {a.gan_dino_mouth} glava {a.gan_dino_head}")
    B_ = {ci: boxes(ch) for ci, ch in enumerate(CHARS)}
    lw = latent_weight(dev, 4.0)
    pw = torch.ones(len(CHARS), 1, H, W, device=dev)
    for ci in range(len(CHARS)):
        for k in ("eye", "mouth"):
            y0, y1, x0, x1 = B_[ci][k]
            pw[ci, :, y0:y1, x0:x1] = a.mouth_px if k == "mouth" else 3.0

    def cut(img, ci, key):
        return torch.stack([img[b, :, B_[c][key][0]:B_[c][key][1], B_[c][key][2]:B_[c][key][3]]
                            for b, c in enumerate(ci.tolist())])

    def window_mouths(zs, ci, w0):
        """Decode frames w0..w0+4 of the span and cut the mouth boxes -> [B,5,3,80,152]."""
        out = []
        for t in range(w0, w0 + NF):
            # t counts 20 fps frames (what SyncNet was trained on); at 25 fps that frame is teacher frame 0,1,3,4 of the five
            pp = t % 4 if NPH == 4 else (0, 1, 3, 4)[t % 4]
            img = dec(zs[t // 4], zs[t // 4 + 1], torch.full((len(ci),), pp, device=dev, dtype=torch.long),
                      ci=ci if nref else None)
            out.append(cut(img.float(), ci, "mouth"))
        return torch.stack(out, 1)

    def judged(img, cik):
        j = dict(full=img, head=cut(img, cik, "head"), eye=cut(img, cik, "eye"), mouth=cut(img, cik, "mouth"))
        if "dmouth" in discs:
            j["dmouth"] = F.interpolate(j["mouth"], scale_factor=2, mode="bilinear", align_corners=False)
        if "dhead" in discs:
            j["dhead"] = j["head"]
        return j

    K = a.unroll
    vis_st = json.loads((PHON / "stats.json").read_text()) if a.viseme else None
    if vis_st:
        say(f"viseme gubitak {a.viseme}: zatvoreno <= {vis_st['closed']:.3f}, učitelj na 'a' {vis_st['open_median']:.3f}")
    dl = endless(DataLoader(Samples(K, 3 + sum(map(ord, a.tag)) + 7777 * d_.rank, a.viseme > 0, a.vis_focus,
                                   {k: float(w) for k, w in (x.split("=") for x in a.char_w)}), batch_size=a.bs, num_workers=a.workers, pin_memory=True, prefetch_factor=4))
    val = load_split("val") if d_.main else []
    if step == 0:
        best = free_run_error(model, val, st, noise_dim=a.noise_dim) if d_.main else 1e9
        say(f"polazno: val slobodno {best:.4f}" + (f"  ({d_.world} GPU, batch {a.bs} po GPU-u)" if d_.world > 1 else ""))
    d_.barrier()
    w_d = dict(full=a.gan, head=a.gan_head, eye=a.gan_local, mouth=a.gan_local, dmouth=a.gan_dino_mouth,
               dhead=a.gan_dino_head)
    clock, t_eval, hist, bad = Clock(a.hours, elapsed), time.time(), [], 0
    while d_.agree(clock.running(), "rank0"):
        frac = clock.frac
        if d_.world > 1:                        # every GPU uses rank 0's schedule, so the weights stay identical
            t_ = torch.tensor([frac], device=dev)
            torch.distributed.broadcast(t_, 0)
            frac = float(t_.item())
        lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt_g.param_groups:
            g["lr"] = lr
        ci, h, f, ph, frames, audio, vis = next(dl)
        ci, f, ph, audio = ci.to(dev), f.to(dev), ph.to(dev), audio.to(dev)
        B = h.shape[0]
        x = st.norm(h.to(dev).flatten(0, 1)).view(B, HIST + K, LC, LH, LW)
        real = frames.to(dev).float().flatten(0, 1) / 255
        hist_l = x[:, :HIST] + 0.05 * torch.randn_like(x[:, :HIST])
        prev = x[:, HIST - 1]
        eps = torch.randn(B, a.noise_dim, device=dev) if a.noise_dim else None
        l_lat, fakes, zs = 0, [], [st.raw(prev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(K):
                if a.noise_dim:
                    eps = 0.9 * eps + 0.436 * torch.randn_like(eps)
                pred = model(hist_l, f[:, k], ci, eps).float()
                l_lat = l_lat + ((pred - x[:, HIST + k]).abs() * lw[ci]).mean() / K
                fakes.append(dec(st.raw(prev), st.raw(pred), ph[:, k], ci=ci if nref else None).float())
                zs.append(st.raw(pred))
                prev = pred
                hist_l = torch.cat([hist_l[:, 1:], pred[:, None]], 1)
            fake = torch.stack(fakes, 1).flatten(0, 1)
            cik = ci.repeat_interleave(K)
            l_pix = ((fake - real).abs() * pw[cik]).mean()
            l_perc = perc(fake * 2 - 1, real * 2 - 1).mean()
            l_pm = torch.zeros((), device=dev)
            if a.lpips_mouth:
                fm, rm = cut(fake, cik, "mouth"), cut(real, cik, "mouth")
                l_pm = perc(F.interpolate(fm, scale_factor=2, mode="bilinear") * 2 - 1,
                            F.interpolate(rm, scale_factor=2, mode="bilinear") * 2 - 1).mean()
            w0 = random.randrange(0, 4 * K - NF + 1)
            v = sync.video(window_mouths(zs, ci, w0))
            s0 = int(w0 * 0.05 * SR)
            with torch.autocast("cuda", enabled=False):
                au = sync.audio(front.logmel(audio[:, s0:s0 + A_LEN].float()))
            l_sync = F.cross_entropy(sync.scale * v.float() @ au.T, torch.arange(B, device=dev))
            jf = judged(fake, cik)
            l_g = {k: -discs[k](jf[k]).mean() for k in discs}
            g_on = step >= a.d_warmup
            l_vis = torch.zeros((), device=dev)
            l_open = torch.zeros((), device=dev)
            if a.viseme or a.open:
                x0, y0, ww, hh = VB
                af = dark_area(fake[:, :, y0:y0 + hh, x0:x0 + ww].float(), real[:, :, y0:y0 + hh, x0:x0 + ww])
                ar = dark_area(real[:, :, y0:y0 + hh, x0:x0 + ww], real[:, :, y0:y0 + hh, x0:x0 + ww])
                l_open = (af - ar).abs().mean()
            if a.viseme:
                vb, vo = vis.to(dev)[:, 0].flatten(), vis.to(dev)[:, 1].flatten()     # [B*K], same order as fake
                l_vis = ((vb * F.relu(af - vis_st["closed"])).sum() / vb.sum().clamp(min=1)
                         + (vo * F.relu(torch.maximum(ar, torch.full_like(ar, vis_st["open_median"])) - af)).sum() / vo.sum().clamp(min=1))
            loss = (l_lat + 0.5 * l_pix + a.lpips * l_perc + a.sync * l_sync + a.viseme * l_vis + a.open * l_open + a.lpips_mouth * l_pm
                    + (sum(w_d[k] * l_g[k] for k in discs) if g_on else 0))
        if not d_.agree(bool(torch.isfinite(loss).item()), "min"):
            bad += 1
            if bad >= 20:
                say(f"GREŠKA: gubitak nije konačan {bad} puta zaredom; prekidam")
                sys.exit(1)
            continue
        bad = 0
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        d_.average_grads(model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            jr, jd = judged(real, cik), judged(fake.detach(), cik)
            l_d = sum(F.relu(1 - discs[k](jr[k])).mean() + F.relu(1 + discs[k](jd[k])).mean() for k in discs)
        opt_d.zero_grad(set_to_none=True)
        l_d.backward()
        d_.average_grads([p for dd in discs.values() for p in dd.parameters()])
        opt_d.step()
        step += 1
        hist.append((l_lat.item(), l_perc.item(), l_sync.item(), l_g["full"].item(), l_g["head"].item(),
                     (l_g["eye"].item() + l_g["mouth"].item()) / 2, l_d.item(), l_vis.item(), l_open.item(),
                     l_g["dmouth"].item() if "dmouth" in l_g else 0.0))
        if step % 200 == 0:
            m = np.mean(hist, 0)
            hist = []
            say(f"korak {step:6d}  {clock.elapsed / 3600:.2f} h  latent {m[0]:.4f}  LPIPS {m[1]:.4f}  sync {m[2]:.3f}  "
                f"G {m[3]:.3f}  G glava {m[4]:.3f}  G oči/usta {m[5]:.3f}  D {m[6]:.3f}" + (f"  glasovi {m[7]:.4f}" if a.viseme else "")
                + (f"  otvor {m[8]:.4f}" if a.open else "") + (f"  G DINO usta {m[9]:.3f}" if a.gan_dino else ""))
        if d_.agree(time.time() - t_eval > a.eval_every or not clock.running(), "rank0"):
            t_eval = time.time()
            if not d_.main:                     # only GPU 0 checks and saves; the others wait
                d_.barrier()
                continue
            e = free_run_error(model, val, st, noise_dim=a.noise_dim)
            if not np.isfinite(e):
                say("GREŠKA: validacija nije konačna; prekidam")
                sys.exit(1)
            state = dict(model=model.state_dict(), cfg=cfg, noise_dim=a.noise_dim, step=step, free=e)
            say(f"  val slobodno {e:.4f}" + ("  <- najbolje" if e < best else "") + f"  (sačuvano {name}_last.pt)")
            if e < best:
                best = e
                torch.save(state, MODELS / f"{name}.pt")
            torch.save(dict(state, opt=opt_g.state_dict(), opt_d=opt_d.state_dict(), disc={k: d.state_dict() for k, d in discs.items()},
                            best=best, elapsed=clock.elapsed), last)
            d_.barrier()
    say(f"kraj: korak {step}")
    d_.close()


if __name__ == "__main__":
    main()
