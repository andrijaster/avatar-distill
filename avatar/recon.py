"""Check of an autoencoder on its own: the decoder on the TRUE latents next to the aligned teacher frames (with the
audio), and how even / how fast the motion is. This is the best the whole model can do with this autoencoder.

    python recon.py --ae models/ae_base.pt --tag AE5 [--limit 2 --seconds 60]
-> results/<tag>_<id>.mp4 (teacher | decoder), results/<tag>.txt
"""
import argparse
import subprocess

import cv2
import numpy as np
import torch

from config import CHARS, FPS, LAT, NPH, REGIONS, RESULTS, audio_path, frames_path, px, videos
from nets import Decoder

ap = argparse.ArgumentParser()
ap.add_argument("--ae", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--limit", type=int, default=2)
ap.add_argument("--seconds", type=int, default=60)
a = ap.parse_args()
dev = "cuda"
dk = torch.load(a.ae, map_location=dev)
nref = dk["cfg"].get("nref", 0)
dec = Decoder(dk["cfg"]["dec"], nref=nref, nph=NPH).to(dev).eval()
dec.load_state_dict(dk["dec"])


def prof(fr, box):
    y0, y1, x0, x1 = box
    g = np.stack([cv2.GaussianBlur(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2.5) for f in fr])
    d = np.abs(np.diff(g, axis=0)).mean((1, 2))
    n = len(d) // NPH * NPH
    ph = np.array([d[i:n:NPH].mean() for i in range(NPH)])
    return np.r_[ph / ph.mean(), d.mean(), np.percentile(d, 95)]


lines = []
RESULTS.mkdir(parents=True, exist_ok=True)
for v in videos("val")[:a.limit]:
    ci = CHARS.index(v["character"])
    n = a.seconds * 5
    z = torch.from_numpy(np.load(LAT / f"{v['id']}.npy").astype(np.float32)).to(dev)[:n + 1]
    out = []
    with torch.no_grad():
        for i in range(0, len(z) - 1, 8):
            idx = torch.arange(i, min(i + 8, len(z) - 1), device=dev)
            ph = torch.arange(NPH, device=dev).repeat(len(idx))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = dec(z[idx].repeat_interleave(NPH, 0), z[idx + 1].repeat_interleave(NPH, 0), ph,
                        ci=torch.full_like(ph, ci) if nref else None).float()
            out.append((x.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy())
    rec = np.concatenate(out)
    cap, real = cv2.VideoCapture(str(frames_path(v))), []
    while len(real) < len(rec):
        ok, f = cap.read()
        if not ok:
            break
        real.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    real = np.stack(real)
    rec = rec[:len(real)]
    for reg in ("mouth", "eyes"):
        b = px(REGIONS[v["character"]][reg])
        pr, pd = prof(real, b), prof(rec, b)
        lines.append(f"{v['id'][:14]} {reg:5s} InfiniteTalk po koraku {np.round(pr[:NPH], 2)} brzina {pr[NPH]:.2f} 95% {pr[NPH + 1]:.2f} | "
                     f"dekoder po koraku {np.round(pd[:NPH], 2)} brzina {pd[NPH]:.2f} ({pd[NPH] / pr[NPH]:.0%}) 95% {pd[NPH + 1]:.2f} ({pd[NPH + 1] / pr[NPH + 1]:.0%})")
        print(lines[-1], flush=True)
    psnr = 10 * np.log10(255 ** 2 / ((real.astype(np.float32) - rec) ** 2).mean())
    lines.append(f"{v['id'][:14]} PSNR {psnr:.2f} dB")
    print(lines[-1], flush=True)
    path = RESULTS / f"{a.tag}_{v['id']}.mp4"
    h, w = real.shape[1], real.shape[2] * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                          "-i", "-", "-t", str(a.seconds), "-i", str(audio_path(v)), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-shortest", str(path)], stdin=subprocess.PIPE)
    for x, y in zip(real, rec):
        p.stdin.write(np.concatenate([x, y], 1).tobytes())
    p.stdin.close()
    p.wait()
(RESULTS / f"{a.tag}.txt").write_text("\n".join(lines) + "\n")
