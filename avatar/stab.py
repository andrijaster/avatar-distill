"""Head-stabilised training videos: the step model no longer has to guess where the head goes.

With large faces (the new characters) the head moves a lot and the audio does not decide where; L1 regression
then draws the mean of the possible positions, a blurred face, and the blur feeds back into the history. Here
every frame is aligned to the character's still image (translation + rotation of the head region, ECC), the
model learns on the aligned frames, and when rendering the frames are moved back along a real head track.

    python stab.py track [--workers 30] [--limit N]   # from SRC_ROOT (frames of the source root)
        -> ROOT/data/frames/<id>.mp4 (aligned, same encoding as prep.py), ROOT/data/track/<id>.npy [n,2,3] f32
    python stab.py check
        -> ROOT/results/stab/stab.txt (how much the picture wanders before / after, per character),
           ROOT/results/stab/<ch>.jpg (mean frame before | after: a sharp mean = good alignment)
Env: AV_ROOT = the new (stabilised) root, STAB_SRC = the root whose data/frames are aligned (default newroot).

Track W [2,3] maps aligned coordinates to the original frame: aligned = warpAffine(orig, W, WARP_INVERSE_MAP),
back: orig ~ warpAffine(aligned, W) (retrack()).
"""
import argparse
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from config import CHARS, DATA, FPS, H, REGIONS, RESULTS, W, px

STAB_SRC = Path(os.environ.get("STAB_SRC") or "work/base").resolve()      # the root whose frames are aligned
TRACK = DATA / "track"
SMOOTH = 1.5            # Gaussian smoothing of the track over time (frames): ECC jitter is not head motion


def read_gray_frames(path, every=1, limit=None):
    cap, out, k = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, f = cap.read()
        if not ok or (limit and len(out) >= limit):
            break
        if k % every == 0:
            out.append(f)
        k += 1
    return out


def reference(ch, idx):
    """The character's still image as InfiniteTalk starts every clip from it: mean of first frames."""
    vs = [v for v in idx if v["character"] == ch and v["split"] == "train"][:24]
    fs = [read_gray_frames(STAB_SRC / "data" / "frames" / f"{v['id']}.mp4", limit=1)[0] for v in vs]
    return np.mean(fs, 0).astype(np.uint8)


def head_mask(ch):
    y0, y1, x0, x1 = px(REGIONS[ch]["head"])
    m = np.zeros((H // 2, W // 2), np.uint8)
    m[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = 255
    return m


def to_params(w):
    return np.array([w[0, 2], w[1, 2], np.arctan2(w[1, 0], w[0, 0])])


def from_params(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]]], np.float32)


def smooth(ps, sigma=SMOOTH):
    if len(ps) < 3:
        return ps
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(ps, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(ps.shape[1])], 1)


def track_one(job):
    """ECC (Euclidean) of each frame's head region to the reference at half size, started from the previous
    frame's result; smoothed; aligned video written."""
    vid, src, ref, mask, out_mp4, out_trk = job
    if out_mp4.exists() and out_trk.exists():
        return vid, None
    cv2.setNumThreads(1)
    frames = read_gray_frames(src)
    tmpl = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(ref, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
    w = np.eye(2, 3, dtype=np.float32)
    ps, fails = [], 0
    for f in frames:
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
        try:
            _, w2 = cv2.findTransformECC(tmpl, g, w.copy(), cv2.MOTION_EUCLIDEAN, crit, mask, 3)
            if np.abs(w2[:, 2]).max() < 60 and abs(np.arctan2(w2[1, 0], w2[0, 0])) < 0.25:
                w = w2
            else:
                fails += 1
        except cv2.error:
            fails += 1
        p = to_params(w)
        ps.append([p[0] * 2, p[1] * 2, p[2]])                 # translation back to full size
    ps = smooth(np.array(ps))
    ws = np.stack([from_params(p) for p in ps])
    tmp = out_mp4.with_suffix(".part.mp4")
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                           "-pix_fmt", "yuv444p", "-g", "20", "-threads", "1", str(tmp)], stdin=subprocess.PIPE)
    for f, wk in zip(frames, ws):
        pr.stdin.write(cv2.warpAffine(f, wk, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE).tobytes())
    pr.stdin.close()
    assert pr.wait() == 0, vid
    tmp.rename(out_mp4)
    np.save(out_trk, ws)
    return vid, (len(frames), fails, ps[:, 0].std(), ps[:, 1].std(), np.degrees(ps[:, 2]).std())


def retrack(frames, ws):
    """Aligned frames [n,H,W,3] back along a head track [m,2,3] (looped if shorter). Lanczos: a bilinear warp there
    and back keeps only ~half of the Laplacian energy (sharpness), Lanczos ~94 %."""
    out = np.empty_like(frames)
    for k, f in enumerate(frames):
        out[k] = cv2.warpAffine(f, ws[k % len(ws)], (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return out


def track(a):
    idx = json.loads((STAB_SRC / "data" / "index.json").read_text())
    idx = [v for v in idx if v["character"] in CHARS]
    (DATA / "frames").mkdir(parents=True, exist_ok=True)
    TRACK.mkdir(parents=True, exist_ok=True)
    (DATA / "index.json").write_text(json.dumps(idx, indent=0))
    jobs = []
    for ch in CHARS:
        ref, mask = reference(ch, idx), head_mask(ch)
        cv2.imwrite(str(DATA / f"ref_{ch}.png"), ref)
        vs = [v for v in idx if v["character"] == ch]
        if a.limit:
            vs = [v for v in vs if v["split"] == "val"][:a.limit]
        jobs += [(v["id"], STAB_SRC / "data" / "frames" / f"{v['id']}.mp4", ref, mask,
                  DATA / "frames" / f"{v['id']}.mp4", TRACK / f"{v['id']}.npy") for v in vs]
    print(f"{len(jobs)} snimaka za poravnanje", flush=True)
    by_ch = {}
    with Pool(a.workers) as p:
        for i, (vid, r) in enumerate(p.imap_unordered(track_one, jobs)):
            if r:
                by_ch.setdefault(vid.split("_")[0], []).append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    for ch, rs in by_ch.items():
        rs = np.array(rs)
        print(f"{ch}: {len(rs)} snimaka, neuspelih ECC kadrova {rs[:, 1].sum() / rs[:, 0].sum() * 100:.2f} %, "
              f"pomak std x {rs[:, 2].mean():.1f} px, y {rs[:, 3].mean():.1f} px, ugao {rs[:, 4].mean():.2f} st.",
              flush=True)


def check(a):
    """Wander = mean |frame - mean frame of the clip| (upper 2/3), before and after, on validation clips."""
    idx = json.loads((DATA / "index.json").read_text())
    out = RESULTS / "stab"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["lutanje slike (prosek |kadar - prosecni kadar snimka|, gornje 2/3 kadra, 0-255): pre -> posle poravnanja"]
    for ch in CHARS:
        vs = [v for v in idx if v["character"] == ch and v["split"] == "val"
              and (DATA / "frames" / f"{v['id']}.mp4").exists()][:6]
        b, af, mb, ma = [], [], [], []
        for v in vs:
            x0 = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in
                           read_gray_frames(STAB_SRC / "data" / "frames" / f"{v['id']}.mp4", every=4)], np.float32)
            x1 = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in
                           read_gray_frames(DATA / "frames" / f"{v['id']}.mp4", every=4)], np.float32)
            n = min(len(x0), len(x1))
            x0, x1 = x0[:n, :480], x1[:n, :480]
            b.append(np.abs(x0 - x0.mean(0)).mean()); af.append(np.abs(x1 - x1.mean(0)).mean())
            mb.append(x0.mean(0)); ma.append(x1.mean(0))
        lines.append(f"{ch:7s} {np.mean(b):5.2f} -> {np.mean(af):5.2f}  ({len(vs)} snimaka)")
        img = np.hstack([mb[0], np.full((480, 8), 255), ma[0]]).astype(np.uint8)
        cv2.putText(img, "prosek pre", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        cv2.putText(img, "prosek posle", (W + 16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        cv2.imwrite(str(out / f"{ch}.jpg"), img)
    (out / "stab.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("track", "check"))
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="only this many validation clips per character (test)")
    a = ap.parse_args()
    {"track": track, "check": check}[a.cmd](a)
