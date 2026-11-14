"""Head-aligned frames at the teacher's own 25 fps, for a decoder that draws 5 frames per latent (AV_NPH=5).

The 20 fps data was made by dropping one teacher frame in five, which leaves one double step in every four frames.
Here every teacher frame is kept. 20 fps frame 4j+p is teacher frame 5j+KEEP[p], so the head track of the 20 fps
clip gives the track of the kept frames as it is (the keyframes 5j are warped exactly as before: latents, step and
mouth models stay valid) and the dropped frame gets the mean of its two neighbours' track.

    python fps25.py check              # which teacher frame each 20 fps frame is (must print the KEEP pattern)
    python fps25.py frames [--workers 30]    # -> DATA/frames25/<id>.mp4, DATA/track25/<id>.npy
"""
import argparse
import json
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np

from config import CHARS, DATA, H, W, teacher_path
from stab import STAB_SRC, TRACK, from_params, read_gray_frames, to_params

KEEP = (0, 1, 3, 4)                 # set by `check`
OUT, TRK = DATA / "frames25", DATA / "track25"


def check(a):
    v = [v for v in json.loads((DATA / "index.json").read_text()) if v["character"] in CHARS][0]
    t = read_gray_frames(teacher_path(v), limit=40)
    s = read_gray_frames(STAB_SRC / "data" / "frames" / f"{v['id']}.mp4", limit=24)
    for n, f in enumerate(s):
        e = [np.abs(f.astype(np.float32) - x).mean() for x in t]
        print(n, int(np.argmin(e)), np.round(sorted(e)[:2], 2), flush=True)


def track25(ws, n25):
    ps = np.stack([to_params(w) for w in ws])
    out = np.full((n25, 3), np.nan, np.float32)
    for n in range(len(ps)):
        m = 5 * (n // 4) + KEEP[n % 4]
        if m < n25:
            out[m] = ps[n]
    idx = np.arange(n25)
    ok = ~np.isnan(out[:, 0])
    for c in range(3):
        out[:, c] = np.interp(idx, idx[ok], out[ok, c])
    return np.stack([from_params(p) for p in out])


def one(job):
    vid, src, trk, out_mp4, out_trk = job
    if out_mp4.exists() and out_trk.exists():
        return vid
    cv2.setNumThreads(1)
    frames = read_gray_frames(src)
    ws = track25(np.load(trk), len(frames))
    tmp = out_mp4.with_suffix(".part.mp4")
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                           "-pix_fmt", "yuv444p", "-g", "25", "-threads", "1", str(tmp)], stdin=subprocess.PIPE)
    for f, wk in zip(frames, ws):
        pr.stdin.write(cv2.warpAffine(f, wk, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE).tobytes())
    pr.stdin.close()
    assert pr.wait() == 0, vid
    tmp.rename(out_mp4)
    np.save(out_trk, ws)
    return vid


def frames(a):
    OUT.mkdir(parents=True, exist_ok=True), TRK.mkdir(parents=True, exist_ok=True)
    idx = [v for v in json.loads((DATA / "index.json").read_text()) if v["character"] in CHARS]
    jobs = [(v["id"], teacher_path(v), TRACK / f"{v['id']}.npy", OUT / f"{v['id']}.mp4", TRK / f"{v['id']}.npy")
            for v in idx if (TRACK / f"{v['id']}.npy").exists()]
    print(f"{len(jobs)} snimaka", flush=True)
    with Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(one, jobs)):
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    # the kept frames must be the old aligned frames: mean abs difference on one clip
    v = idx[0]
    a25 = read_gray_frames(OUT / f"{v['id']}.mp4", limit=40)
    a20 = read_gray_frames(DATA / "frames" / f"{v['id']}.mp4", limit=24)
    d = [np.abs(a20[n].astype(np.float32) - a25[5 * (n // 4) + KEEP[n % 4]]).mean() for n in range(24)]
    print(f"provera: poravnati 20 fps prema 25 fps na zadržanim kadrovima, sr. aps. razlika {np.mean(d):.2f} (0..255)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "frames"))
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    {"check": check, "frames": frames}[a.cmd](a)
