"""Where the mouth, the eyes and the head are, found automatically from the teacher videos (no landmarks, so it works
for photos, 3D and anime alike): the mouth is where the picture changes most while the character speaks, the eyes
are the strongest change above it (blinks), the head box is placed relative to them. Box sizes are the defaults of
config._DEFAULT (crops of a batch are stacked), only their position is found.

    python regions.py auto [--out regions.json]          # from ROOT/data/frames (after prep.py frames)
    python regions.py compare --ref regions_manual.json  # distance of the automatic boxes to hand-set ones (latents)
"""
import argparse
import json

import cv2
import numpy as np

from config import CHARS, H, ROOT, W, _DEFAULT, frames_path, videos


def motion_map(ch, n_videos=24, every=2, max_frames=400):
    acc, n = np.zeros((H, W), np.float64), 0
    for v in [v for v in videos("train") if v["character"] == ch][:n_videos]:
        cap, prev, k = cv2.VideoCapture(str(frames_path(v))), None, 0
        while k < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            k += 1
            if k % every:
                continue
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                acc += np.abs(g - prev)
                n += 1
            prev = g
    return cv2.GaussianBlur((acc / max(n, 1)).astype(np.float32), (0, 0), 6)


def box_at(cy, cx, size, lim_r=H // 8, lim_c=W // 8):
    """Latent box of the default size (rows, cols) centred at pixel (cy, cx), kept inside the frame."""
    hr, hc = size
    r0 = int(round(cy / 8 - hr / 2))
    c0 = int(round(cx / 8 - hc / 2))
    r0, c0 = min(max(r0, 0), lim_r - hr), min(max(c0, 0), lim_c - hc)
    return [r0, r0 + hr, c0, c0 + hc]


def size(k):
    b = _DEFAULT[k]
    return b[1] - b[0], b[3] - b[2]


def find(ch):
    e = motion_map(ch)
    mid = np.zeros_like(e)
    mid[int(H * 0.25):int(H * 0.80), int(W * 0.25):int(W * 0.75)] = 1           # the face sits in the middle
    my, mx = np.unravel_index(np.argmax(e * mid), e.shape)
    band = np.zeros_like(e)
    band[max(0, my - 230):max(1, my - 60), int(W * 0.15):int(W * 0.85)] = 1     # eyes: well above the mouth
    eb = e * band
    rows = eb.max(1)
    ey = int(np.argmax(rows))
    cols = np.flatnonzero(eb[ey] > 0.5 * eb[ey].max())
    ex = int((cols.min() + cols.max()) / 2) if len(cols) else mx
    r = {"mouth": box_at(my, mx, size("mouth")), "mouth_loss": box_at(my, mx, size("mouth_loss")),
         "eyes": box_at(ey, ex, size("eyes"))}
    hr, hc = size("head")
    bottom = r["mouth"][1] + 4
    c0 = min(max(int(round(mx / 8 - hc / 2)), 0), W // 8 - hc)
    r["head"] = [max(bottom - hr, 0), max(bottom - hr, 0) + hr, c0, c0 + hc]
    m = r["mouth"]
    r["hybrid"] = [m[0] - 2, min(m[1] + 4, H // 8), max(m[2] - 2, 0), min(m[3] + 2, W // 8)]
    return r, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("auto", "compare"))
    ap.add_argument("--out", default=str(ROOT / "regions.json"))
    ap.add_argument("--ref", default="")
    a = ap.parse_args()
    res = {}
    for ch in CHARS:
        r, e = find(ch)
        res[ch] = r
        img = cv2.applyColorMap(np.clip(e / e.max() * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        for k, col in (("mouth", (0, 255, 0)), ("eyes", (255, 255, 0)), ("head", (255, 255, 255))):
            b = r[k]
            cv2.rectangle(img, (b[2] * 8, b[0] * 8), (b[3] * 8, b[1] * 8), col, 2)
        (ROOT / "results" / "regions").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ROOT / "results" / "regions" / f"{ch}.jpg"), img)
    if a.cmd == "auto":
        open(a.out, "w").write(json.dumps(res, indent=1))
        print(json.dumps(res))
    else:
        ref = json.load(open(a.ref))
        for ch in CHARS:
            d = {k: float(np.abs(np.array(res[ch][k][:2]) - np.array(ref[ch][k][:2])).mean() / 2
                          + np.abs(np.array(res[ch][k][2:]) - np.array(ref[ch][k][2:])).mean() / 2)
                 for k in ("mouth", "eyes", "head") if k in ref[ch]}
            iou = {}
            for k in ("mouth", "eyes", "head"):
                p, q = res[ch][k], ref[ch][k]
                inter = max(0, min(p[1], q[1]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[2], q[2]))
                uni = (p[1] - p[0]) * (p[3] - p[2]) + (q[1] - q[0]) * (q[3] - q[2]) - inter
                iou[k] = inter / uni
            print(f"{ch:7s} " + "  ".join(f"{k}: auto {res[ch][k]} manual {ref[ch][k]} IoU {iou[k]:.2f}" for k in iou),
                  flush=True)


if __name__ == "__main__":
    main()
