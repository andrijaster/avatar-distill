"""AE latent of every keyframe (frame 4j) of every video, plus statistics for `step`.

    python latents.py [--ckpt models/ae_base.pt] [--shard 0 --of 2]
    python latents.py --stats-only
-> data/lat/<id>.npy [n_lat,16,90,52] f16 (latent j = frame 4j); data/lat_stats.npz: per-channel mean / std
   and per character the start latent ("canon"): the mean of the videos' first latents (InfiniteTalk starts
   every clip from the same still image, so this is that image's latent).
"""
import argparse

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import CHARS, DATA, LAT, MODELS, NPH, WIN, frames_path, logger, videos
from nets import Encoder, expand_window


class Keyframes(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, out = self.items[i]
        cv2.setNumThreads(1)
        cap, fr, k = cv2.VideoCapture(str(frames_path(v))), [], 0
        n_lat = (v["frames"] + 3) // 4
        while len(fr) < (n_lat if WIN == 1 else NPH * n_lat + WIN):
            ok, f = cap.read()
            if not ok:
                break
            if WIN > 1 or k % NPH == 0:
                fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            k += 1
            if WIN > 1 and len(fr) >= NPH * (n_lat - 1) + WIN // 2 + 1:
                break
        if not fr:
            return str(out), None
        fr = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2)
        if WIN > 1:                               # window key-P..key+P of every keyframe, edges repeated
            P = WIN // 2
            n = min(n_lat, (len(fr) - 1) // NPH + 1)
            idx = (NPH * torch.arange(n)[:, None] + torch.arange(-P, P + 1)[None]).clamp(0, len(fr) - 1)
            return str(out), (fr, idx)
        return str(out), fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(MODELS / "ae_base.pt"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    if a.stats_only:
        return stats()
    say = logger("latents")
    dev = "cuda"
    enc = Encoder(win=WIN).to(dev).eval()
    s = torch.load(a.ckpt, map_location=dev)
    enc.load_state_dict(expand_window(s["enc"], WIN))
    say(f"AE {a.ckpt}: korak {s.get('step')}, val PSNR {s.get('psnr', 0):.2f} dB")
    LAT.mkdir(parents=True, exist_ok=True)
    items = [(v, LAT / f"{v['id']}.npy") for v in videos()][a.shard::a.of]
    items = [(v, o) for v, o in items if not o.exists()]
    dl = DataLoader(Keyframes(items), batch_size=None, num_workers=12, prefetch_factor=2)
    for i, (out, fr) in enumerate(dl):
        if fr is None:
            continue
        zs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if WIN > 1:
                fr, idx = fr
                fr = fr.to(dev)
                for k in range(0, len(idx), 32):
                    zs.append(enc(fr[idx[k:k + 32].to(dev)].flatten(1, 2).float() / 255)[0].float())
            else:
                for k in range(0, len(fr), 64):
                    zs.append(enc(fr[k:k + 64].to(dev).float() / 255)[0].float())
        np.save(out, torch.cat(zs).cpu().numpy().astype(np.float16))
        if i % 100 == 0:
            say(f"{i}/{len(items)}")
    say(f"gotovo: {len(items)} snimaka (deo {a.shard}/{a.of})")


def stats():
    say = logger("latents")
    s1 = s2 = 0
    n = 0
    firsts = {ch: [] for ch in CHARS}
    for v in videos():
        z = np.load(LAT / f"{v['id']}.npy").astype(np.float64)
        s1 = s1 + z.sum((0, 2, 3))
        s2 = s2 + (z ** 2).sum((0, 2, 3))
        n += z.shape[0] * z.shape[2] * z.shape[3]
        firsts[v["character"]].append(z[0].astype(np.float32))
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-8))
    np.savez(DATA / "lat_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32),
             canon=np.stack([np.mean(firsts[ch], 0) for ch in CHARS]).astype(np.float32))
    say(f"statistika: {sum(len(f) for f in firsts.values())} snimaka; std po kanalu {np.round(std, 2)}")


if __name__ == "__main__":
    main()
