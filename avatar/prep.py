"""Prepare the InfiniteTalk videos: 25 -> 20 fps re-encode (keyframe every 20 frames), index with a
train / val split, and motion maps for checking the eye / mouth regions.

    python prep.py frames [--workers 32]      # -> data/frames/<id>.mp4, data/index.json
    python prep.py maps                       # -> results/prep/motion_<ch>.png (mean frame + where it moves, regions drawn)
"""
import argparse
import json
import subprocess
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
import soundfile as sf

from config import CHARS, DATA, FPS, FRAMES, H, REGIONS, RESULTS, SRC, W, audio_path, frames_path, px, videos


def one(job):
    vid, src, out = job
    if not out.exists():
        tmp = out.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-vf", f"fps={FPS}",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv444p", "-g", "20",
                        "-threads", "1", str(tmp)], check=True)
        tmp.rename(out)
    cap = cv2.VideoCapture(str(out))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return vid, n, (w, h)


def frames(a):
    FRAMES.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in open(SRC / "data" / "manifest.jsonl")]
    jobs = [(m["id"], SRC / "out" / f"{m['id']}.mp4", FRAMES / f"{m['id']}.mp4") for m in man
            if (SRC / "out" / f"{m['id']}.mp4").exists()]
    print(f"{len(jobs)} od {len(man)} snimaka iz manifesta postoji; prebacujem na {FPS} fps", flush=True)
    res = {}
    with Pool(a.workers) as p:
        for i, (vid, n, size) in enumerate(p.imap_unordered(one, jobs)):
            res[vid] = (n, size)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    # split: per (character, language), every 25th video (sorted by id) is validation
    groups = defaultdict(list)
    for m in man:
        if m["id"] in res:
            groups[(m["character"], m["language"])].append(m)
    idx = []
    for (ch, lang), ms in sorted(groups.items()):
        for k, m in enumerate(sorted(ms, key=lambda m: m["id"])):
            n, size = res[m["id"]]
            assert size == (W, H), f"{m['id']}: {size}"
            secs = sf.info(str(audio_path(m))).duration
            n = min(n, int(secs * FPS))                       # frames that have audio
            idx.append(dict(id=m["id"], character=ch, language=lang, frames=n, seconds=round(n / FPS, 2),
                            split="val" if k % 25 == 12 else "train"))
    (DATA / "index.json").write_text(json.dumps(idx, indent=0))
    for s in ("train", "val"):
        vs = [v for v in idx if v["split"] == s]
        print(f"{s}: {len(vs)} snimaka, {sum(v['seconds'] for v in vs) / 3600:.2f} h", flush=True)


def maps(a):
    """Mean frame and per-pixel temporal std over many frames of 40 videos per character, with the
    configured eye / mouth boxes drawn, so the regions can be checked by eye."""
    out = RESULTS / "prep"
    out.mkdir(parents=True, exist_ok=True)
    for ch in CHARS:
        vs = [v for v in videos("train") if v["character"] == ch][:40]
        s1 = np.zeros((H, W, 3)); s2 = np.zeros((H, W, 3)); n = 0
        for v in vs:
            cap = cv2.VideoCapture(str(frames_path(v)))
            k = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if k % 5 == 0:
                    x = f.astype(np.float64)
                    s1 += x; s2 += x * x; n += 1
                k += 1
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)).mean(-1)
        heat = cv2.applyColorMap(np.clip(std * 255 / max(std.max(), 1), 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        img = np.concatenate([mean.astype(np.uint8), heat], 1)
        for off in (0, W):
            for name, col in (("eyes", (0, 255, 0)), ("mouth", (0, 0, 255)), ("mouth_loss", (255, 255, 255))):
                y0, y1, x0, x1 = px(REGIONS[ch][name])
                cv2.rectangle(img, (x0 + off, y0), (x1 + off - 1, y1 - 1), col, 1)
        cv2.imwrite(str(out / f"motion_{ch}.png"), img)
        ys, xs = np.where(std > np.percentile(std, 99.5))
        print(f"{ch}: {n} kadrova; najjače kretanje (99.5 percentil) u redovima {ys.min()}-{ys.max()}, "
              f"kolonama {xs.min()}-{xs.max()} (px); latent redovi {ys.min() // 8}-{ys.max() // 8}, "
              f"kolone {xs.min() // 8}-{xs.max() // 8}", flush=True)
        # where the bust ends: the lowest row that ever differs from the background
        bg = mean[-8:].reshape(-1, 3).mean(0)
        rows = np.where(np.abs(mean - bg).sum(-1).max(1) > 30)[0]
        print(f"{ch}: lik zauzima redove {rows.min()}-{rows.max()} px", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("frames", "maps"))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    {"frames": frames, "maps": maps}[a.cmd](a)
