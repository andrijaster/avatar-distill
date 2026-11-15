"""Shared settings for the InfiniteTalk-data avatar (own model, full 720x416 frame, smaller nets).

Teacher data (AV_SRC, read only), e.g. InfiniteTalk renders:
    $AV_SRC/out/<id>.mp4      416x720, 25 fps
    $AV_SRC/data/manifest.jsonl  {"id", "character", "language", ...} per line;  $AV_SRC/data/wav/<id>.wav (16 kHz mono)
Everything we make goes to AV_ROOT:
    data/frames/<id>.mp4   20 fps re-encode (keyframe every 20 frames, cheap seeking)
    data/index.json        id, character, language, frames, seconds, split
    data/lat/<id>.npy      AE latents of keyframes (frame 4j), [n,16,90,52] f16
    data/feat/<id>.npy     Whisper-tiny features per latent, [n,40,384] f16
    data/lat_stats.npz     per-channel mean/std, per-character canon (start) latent
    models/ logs/ results/ done/ (stage markers of pipeline.sh)
"""
import json
import os
import time
from pathlib import Path

import torch.multiprocessing

# DataLoader workers hand batches over through files, not /dev/shm (the container's shared memory ran out
# after 5 h of AE training: "unable to open shared memory object")
torch.multiprocessing.set_sharing_strategy("file_system")

ROOT = Path(os.environ.get("AV_ROOT", "work/base")).resolve()
SRC = Path(os.environ.get("AV_SRC", "teacher")).resolve()
CODE = Path(__file__).resolve().parent
DATA, MODELS, LOGS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "logs", ROOT / "results"
# AV_NPH: frames the decoder draws per latent. 4 = the 20 fps re-encode (every 5th teacher frame dropped: one double
# step in every four frames, which the decoder learns as a stop-and-jump). 5 = the teacher's own 25 fps (fps25.py):
# keyframe 5j of the 25 fps video is keyframe 4j of the 20 fps one, so the audio features and step models stay valid.
NPH = int(os.environ.get("AV_NPH", "4"))
# AV_ENC_WIN: frames the encoder sees per latent (1 = the keyframe only; 5 = frames key-2..key+2, so the latent
# also carries the motion between keyframes). AV_LAT: folder of the latents (a new encoder needs its own).
WIN = int(os.environ.get("AV_ENC_WIN", "1"))
FRAMES = DATA / ("frames" if NPH == 4 else f"frames{5 * NPH}")
LAT, FEAT = DATA / os.environ.get("AV_LAT", "lat"), DATA / os.environ.get("AV_FEAT", "feat")
WHISPER = CODE / "whisper-tiny"

H, W = 720, 416                 # full frame, nothing cropped (hair, ears, buns, shoulders)
LC, LH, LW = 16, H // 8, W // 8  # latent 16 x 90 x 52
HIST = 8                        # step sees the last 8 latents (1.6 s)
FPS, SR = 5 * NPH, 16000        # NPH frames per latent -> 5 latents/s
def _chars():
    if os.environ.get("AV_CHARS"):
        return tuple(os.environ["AV_CHARS"].split(","))
    if (ROOT / "data" / "index.json").exists():                  # every character of the prepared data
        return tuple(sorted({v["character"] for v in json.loads((ROOT / "data" / "index.json").read_text())}))
    return tuple(sorted({json.loads(l)["character"] for l in open(SRC / "data" / "manifest.jsonl")}))


CHARS = _chars()

# Regions in latent units (1 = 8 px): (row0, row1, col0, col1). Measured on the InfiniteTalk frames
# (both busts sit in the same place; see results/prep/motion_*.png), with a margin for head motion.
# hybrid: where the mouth model of the hybrid draws (soft mask); head: the head discriminator's box.
_DEFAULT = dict(eyes=(37, 49, 12, 40), mouth=(46, 56, 17, 36), mouth_loss=(47, 55, 19, 34),
                hybrid=(45, 59, 15, 38), head=(19, 57, 4, 48))
REGIONS = {}
# Other characters (another data set): ROOT/regions.json {"<char>": {"mouth": [r0, r1, c0, c1], ...}}.
# Every box except hybrid must keep the default size (the crops of a batch are stacked), only moved.
if (ROOT / "regions.json").exists():
    for _ch, _r in json.loads((ROOT / "regions.json").read_text()).items():
        REGIONS[_ch] = dict(_DEFAULT, **{k: tuple(b) for k, b in _r.items()})
        for _k, _b in REGIONS[_ch].items():
            _d = _DEFAULT[_k]
            assert _k == "hybrid" or (_b[1] - _b[0], _b[3] - _b[2]) == (_d[1] - _d[0], _d[3] - _d[2]), (_ch, _k, _b)
for _ch in CHARS:                # no regions.json yet (before regions.py auto): default boxes
    REGIONS.setdefault(_ch, dict(_DEFAULT))


def hybrid_masks(feather=5):
    """Soft mask of the hybrid's mouth region per character, [n_chars, 1, LH, LW] (torch, CPU)."""
    import torch
    import torch.nn.functional as F
    mk = torch.zeros(len(CHARS), 1, LH, LW)
    for i, ch in enumerate(CHARS):
        r0, r1, c0, c1 = REGIONS[ch]["hybrid"]
        mk[i, :, r0:r1, c0:c1] = 1
        if os.environ.get("AV_HYB_EYES"):                # the mouth expert also draws the eyes (it commits to one blink)
            r0, r1, c0, c1 = REGIONS[ch]["eyes"]
            mk[i, :, r0:r1, c0:c1] = 1
    p = feather // 2
    return F.conv2d(F.pad(mk, (p, p, p, p), mode="replicate"), torch.ones(1, 1, feather, feather) / feather ** 2)


def lip_boxes(ch):
    """(x, y, w, h) px boxes of the lip meters: lipmeter.py (mouth box) and visemes.py (tighter, 80x48)."""
    y0, y1, x0, x1 = px(REGIONS[ch]["mouth"])
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    return (x0 + 2, y0 - 3, 140, 80), (cx - 44, cy - 24, 80, 48)


def px(box):
    """latent box -> pixel box (y0, y1, x0, x1)."""
    return tuple(v * 8 for v in box)


# Model sizes. "small" is the default here: about half the decoder / step compute of own/ (wide).
SIZES = {
    "small": dict(dec=96, step=(96, 144, 192), aud=192),
    "base": dict(dec=128, step=(128, 192, 256), aud=256),
    # transformer step model of the size of "small" (AV_SIZE=dit)
    "dit": dict(dec=96, step=(96, 144, 192), aud=192, arch="dit",
                dit=dict(dim=192, depth=8, heads=4, tdim=96, tdepth=2, patch=4, head=64)),
}
SIZE = os.environ.get("AV_SIZE", "small")


def index():
    return json.loads((DATA / "index.json").read_text())


def videos(split=None, min_frames=48):
    return [v for v in index() if (split is None or v["split"] == split) and v["frames"] >= min_frames]


def frames_path(v):
    return FRAMES / f"{v['id']}.mp4"


def audio_path(v):
    return SRC / "data" / "wav" / f"{v['id']}.wav"


def teacher_path(v):
    return SRC / "out" / f"{v['id']}.mp4"


def logger(name):
    LOGS.mkdir(parents=True, exist_ok=True)
    f = open(LOGS / f"{name}.log", "a")

    def say(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return say


class Clock:
    """Training time budget that survives a restart: elapsed seconds are stored in the checkpoint."""

    def __init__(self, hours, elapsed=0.0):
        self.total, self.t0 = hours * 3600, time.time() - elapsed

    @property
    def elapsed(self):
        return time.time() - self.t0

    @property
    def frac(self):
        return min(1.0, self.elapsed / self.total)

    def running(self):
        return self.elapsed < self.total


class endless:
    """Batches of an endless DataLoader for ever: when a worker loses its hand-over file ("unable to open shared
    memory object", seen after hours on the cluster) the loader is started again instead of the training dying.
    The workers are started here, at construction (not at the first batch): started after the main process has
    already opened a video with OpenCV they hang for ever."""

    def __init__(self, loader):
        self.loader, self.it = loader, iter(loader)

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                return next(self.it)
            except RuntimeError as e:
                if "shared memory" not in str(e) and "DataLoader worker" not in str(e):
                    raise
                print(f"data loader failed ({str(e).splitlines()[0][:120]}); restarting it", flush=True)
                self.it = None
                time.sleep(5)
                self.it = iter(self.loader)


def logger(name):
    LOGS.mkdir(parents=True, exist_ok=True)
    f = open(LOGS / f"{name}.log", "a")

    def say(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return say


class Clock:
    """Training time budget that survives a restart: elapsed seconds are stored in the checkpoint."""

    def __init__(self, hours, elapsed=0.0):
        self.total, self.t0 = hours * 3600, time.time() - elapsed

    @property
    def elapsed(self):
        return time.time() - self.t0

    @property
    def frac(self):
        return min(1.0, self.elapsed / self.total)

    def running(self):
        return self.elapsed < self.total
