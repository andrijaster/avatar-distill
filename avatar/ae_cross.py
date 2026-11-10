"""How well does an autoencoder work on characters it never saw? Reconstruction of the validation videos of
the current data set (AV_ROOT / AV_CHARS) through several AE checkpoints, per character.

    python ae_cross.py --ckpt "AE 2 lika=models/ae_base.pt" "AE 4 nova=newroot/models/ae_base.pt" --out results/ae_cross
-> <out>/ae_cross.txt (PSNR / LPIPS whole frame and mouth box, per character), <out>/<char>.jpg
   (original | each AE: whole frame, and the mouth box 2x), <out>/<char>_greske.jpg (per AE: one frame's error
   and the mean error over all validation windows, |reconstruction - original| as a heat map, 0 .. ERR_MAX)
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from ae import read_frames
from config import CHARS, REGIONS, ROOT, frames_path, logger, px, videos
from nets import ColorEnc, Decoder, Encoder

ERR_MAX = 0.12                 # error (0..1 scale, mean over RGB) shown as the hottest colour


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    cdim = ck["cfg"].get("cdim", 0)
    e, d = Encoder().to(dev).eval(), Decoder(ck["cfg"]["dec"], cdim).to(dev).eval()
    e.load_state_dict(ck["enc"]), d.load_state_dict(ck["dec"])
    if cdim:                                    # colour code from one frame of the character (here: of the same clip)
        c = ColorEnc(cdim).to(dev).eval()
        c.load_state_dict(ck["cenc"])
        d.color_enc = c
    return e, d


@torch.no_grad()
def recon(e, d, clip, dev):
    """clip [5,3,H,W] u8 (frames 4t..4t+4) -> the 4 frames rebuilt from the two keyframe latents, [4,3,H,W] 0..1."""
    x = clip.to(dev).float()[None] / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, _ = e(torch.cat([x[:, 0], x[:, 4]]))
        col = d.color_enc(x[:, 2]).float().repeat(4, 1) if d.cdim else None
        out = d(mu[:1].repeat(4, 1, 1, 1), mu[1:].repeat(4, 1, 1, 1), torch.arange(4, device=dev), col).float()
    return out.clamp(0, 1), x[0, :4]


def color_fit(o, t):
    """Per frame and channel, the best a*o + b for t (least squares): what is left is the error of shape and
    texture, not of colour."""
    om, tm = o.mean((2, 3), keepdim=True), t.mean((2, 3), keepdim=True)
    k = ((o - om) * (t - tm)).mean((2, 3), keepdim=True) / ((o - om) ** 2).mean((2, 3), keepdim=True).clamp_min(1e-8)
    return (k * (o - om) + tm).clamp(0, 1)


def color_fit_local(o, t, k=31):
    """Like color_fit, but a and b vary slowly over the frame (fitted in k x k windows, as a guided filter):
    removes colour shifts that differ between background, skin and clothes, keeps edges and texture."""
    import torch.nn.functional as F
    box = lambda x: F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    om, tm = box(o), box(t)
    a = (box(o * t) - om * tm) / (box(o * o) - om * om + 1e-4)
    b = tm - a * om
    return (box(a) * o + box(b)).clamp(0, 1)


def psnr(a, b):
    return (10 * torch.log10(1 / ((a - b) ** 2).mean((1, 2, 3)).clamp_min(1e-10))).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help='"name=path" (path relative to the avatar folder)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-video", type=int, default=6, help="windows per validation video")
    a = ap.parse_args()
    dev = "cuda"
    base = ROOT.parent
    cks = [(n, (base / p) if not Path(p).is_absolute() else Path(p)) for n, p in (c.split("=", 1) for c in a.ckpt)]
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    say = logger("ae_cross")
    import lpips
    perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    rng = random.Random(3)
    clips = {ch: [] for ch in CHARS}
    for v in videos("val"):
        for _ in range(a.per_video):
            fr = read_frames(frames_path(v), rng.randrange(0, max(1, v["frames"] - 6)) // 4 * 4, 5)
            if len(fr) == 5:
                clips[v["character"]].append(torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2))
    res, shows, errs = {}, {}, {}
    for name, path in cks:
        e, d = load(path, dev)
        for ch in CHARS:
            y0, y1, x0, x1 = px(REGIONS[ch]["mouth"])
            p, l, pm, pc, pcl = [], [], [], [], []
            acc = torch.zeros(720, 416, device=dev)
            for i, c in enumerate(clips[ch]):
                o, t = recon(e, d, c, dev)
                acc += (o - t).abs().mean(1).mean(0)
                p += psnr(o, t)
                pc += psnr(color_fit(o, t), t)
                pcl += psnr(color_fit_local(o, t), t)
                pm += psnr(o[..., y0:y1, x0:x1], t[..., y0:y1, x0:x1])
                l += perc(o * 2 - 1, t * 2 - 1).flatten().tolist()
                if i == 0:
                    shows.setdefault(ch, [(t[0] * 255).byte().permute(1, 2, 0).cpu().numpy()])
                    shows[ch].append((o[0] * 255).byte().permute(1, 2, 0).cpu().numpy())
                    errs.setdefault(ch, []).append([(o[0] - t[0]).abs().mean(0).cpu().numpy()])
            errs[ch][-1].append((acc / max(1, len(clips[ch]))).cpu().numpy())
            res[(name, ch)] = (np.mean(p), np.mean(l), np.mean(pm), np.mean(pc), np.mean(pcl))
            say(f"{name:14s} {ch:7s} PSNR {np.mean(p):.2f} dB  LPIPS {np.mean(l):.4f}  usta PSNR {np.mean(pm):.2f} dB "
                f"posle boje {np.mean(pc):.2f} / lokalno {np.mean(pcl):.2f} dB "
                f"({len(clips[ch])} isečaka)")
        del e, d
    names = [n for n, _ in cks]
    lines = [f"Rekonstrukcija validacionih snimaka ({ROOT.name}: {', '.join(CHARS)}), {a.per_video} isečaka po snimku",
             "PSNR posle boje: rekonstrukciji se boje linearno poravnaju sa originalom (po kadru i kanalu),"
             " pa ostaje greška oblika i teksture; lokalno: poravnanje u prozorima 32 px (pozadina, koža, odeća posebno)",
             f"{'lik':8s}" + "".join(f" | {n:>50s}" for n in names),
             f"{'':8s}" + " | PSNR dB  LPIPS  usta PSNR dB  posle boje  lokalno" * len(names)]
    for ch in CHARS:
        lines.append(f"{ch:8s}" + "".join(f" | {res[(n, ch)][0]:7.2f} {res[(n, ch)][1]:6.4f} {res[(n, ch)][2]:12.2f}"
                                          f" {res[(n, ch)][3]:11.2f} {res[(n, ch)][4]:8.2f}" for n in names))
    lines.append(f"{'prosek':8s}" + "".join(
        f" | {np.mean([res[(n, c)][0] for c in CHARS]):7.2f} {np.mean([res[(n, c)][1] for c in CHARS]):6.4f} "
        f"{np.mean([res[(n, c)][2] for c in CHARS]):12.2f} {np.mean([res[(n, c)][3] for c in CHARS]):11.2f}"
        f" {np.mean([res[(n, c)][4] for c in CHARS]):8.2f}"
        for n in names))
    (out / "ae_cross.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    for ch in CHARS:
        y0, y1, x0, x1 = px(REGIONS[ch]["mouth"])
        cols = ["original"] + names
        full = []
        for img, lab in zip(shows[ch], cols):
            f = np.ascontiguousarray(img[..., ::-1])
            m = cv2.resize(f[y0:y1, x0:x1], ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_NEAREST)
            col = np.full((720 + m.shape[0] + 40, 416, 3), 255, np.uint8)
            col[40:760] = f
            col[760:760 + m.shape[0], (416 - m.shape[1]) // 2:(416 - m.shape[1]) // 2 + m.shape[1]] = m
            cv2.putText(col, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            full.append(col)
        cv2.imwrite(str(out / f"{ch}.jpg"), np.hstack(full), [cv2.IMWRITE_JPEG_QUALITY, 92])

        def heat(err, lab):
            h = cv2.applyColorMap(np.clip(err / ERR_MAX * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            col = np.full((760, 416, 3), 255, np.uint8)
            col[40:] = h
            cv2.putText(col, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            return col
        orig = np.vstack([np.full((40, 416, 3), 255, np.uint8), np.ascontiguousarray(shows[ch][0][..., ::-1])])
        cv2.putText(orig, "original", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        rows = [orig]
        for k, n in enumerate(names):
            rec = np.vstack([np.full((40, 416, 3), 255, np.uint8), np.ascontiguousarray(shows[ch][k + 1][..., ::-1])])
            cv2.putText(rec, n, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            one, mean = errs[ch][k]
            rows.append(np.hstack([rec, heat(one, "greska, ovaj kadar"), heat(mean, "prosecna greska")]))
        w = max(r.shape[1] for r in rows)
        rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]
        bar = np.full((50, w, 3), 255, np.uint8)
        g = cv2.applyColorMap(np.linspace(0, 255, 400).astype(np.uint8)[None].repeat(16, 0), cv2.COLORMAP_INFERNO)
        bar[8:24, 8:408] = g
        cv2.putText(bar, f"0      greska (|rekonstrukcija - original|, 0-255)      {ERR_MAX * 255:.0f}+", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(str(out / f"{ch}_greske.jpg"), np.vstack(rows + [bar]), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
