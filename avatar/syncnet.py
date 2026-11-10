"""Our lip-sync judge (from own/syncnet.py), trained from scratch on the InfiniteTalk videos: does this
mouth (5 frames, 250 ms) go with this audio (0.45 s log-mel)? Contrastive inside the batch; the same
clip shifted by 0.5-3 s is an extra hard negative. Used as a loss in step3.py.

    python syncnet.py train --hours 3      # -> models/syncnet.pt (best val accuracy among 128)
    python syncnet.py check                # sync score vs audio offset on validation clips (peak should be ~0 ms)
Mouth crop: the character's mouth box (config.REGIONS, 80x152 px), full resolution.
"""
import argparse
import random
import time

import cv2
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from config import CHARS, MODELS, REGIONS, SR, audio_path, frames_path, logger, px, videos
from audio import WhisperFeat
from nets import A_AFTER, A_BEFORE, A_LEN, NF, SyncNet


def mouth_box(ch):
    return px(REGIONS[ch]["mouth"])


def crop(frames, ch):
    """[n,3,H,W] -> mouth crops [n,3,80,152]."""
    y0, y1, x0, x1 = mouth_box(ch)
    return frames[..., y0:y1, x0:x1]


def crop_shifted(frames, ch, dy, dx):
    y0, y1, x0, x1 = mouth_box(ch)
    return frames[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]


def augment(m, rng):
    """m [5,3,h,w] 0..1, same change on all 5 frames: blur (our decoder is softer than the teacher), colour."""
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        s = rng.uniform(0.5, 1.5)
        g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * s * s))
        g = g / g.sum()
        c = m.shape[1]
        m = F.conv2d(F.pad(m, (k // 2,) * 4, mode="replicate"), (g[:, None] * g[None]).expand(c, 1, k, k), groups=c)
    if rng.random() < 0.8:
        m = (m - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.06, 0.06)
        m = m * torch.tensor([rng.uniform(0.95, 1.05) for _ in range(3)])[None, :, None, None]
    return m.clamp(0, 1)


class Pairs(IterableDataset):
    """(char, mouths [5,3,h,w] float, audio [A_LEN], same-clip audio shifted 0.5-3 s [A_LEN])."""

    def __init__(self, split, seed, aug=False, fixed=False):
        self.split, self.seed, self.aug, self.fixed = split, seed, aug, fixed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 997 + (0 if self.fixed else int(time.time())))
        cv2.setNumThreads(1)
        vids = [v for v in videos(self.split) if v["frames"] > 120]
        while True:
            v = rng.choice(vids)
            ch, n = v["character"], v["frames"]
            k = rng.randrange(4, n - NF - 4)
            cap = cv2.VideoCapture(str(frames_path(v)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            fr = [cap.read()[1] for _ in range(NF)]
            cap.release()
            if any(f is None for f in fr):
                continue
            x = torch.from_numpy(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr])).permute(0, 3, 1, 2).float() / 255
            s0 = int((k * 0.05 - A_BEFORE) * SR)
            s1 = int(s0 + rng.choice([-1, 1]) * rng.uniform(0.5, 3.0) * SR)
            ap = str(audio_path(v))
            tot = sf.info(ap).frames
            if s0 < 0 or s0 + A_LEN > tot or s1 < 0 or s1 + A_LEN > tot:
                continue
            a0 = sf.read(ap, start=s0, frames=A_LEN, dtype="float32")[0]
            a1 = sf.read(ap, start=s1, frames=A_LEN, dtype="float32")[0]
            if self.aug:
                m = augment(crop_shifted(x, ch, rng.randint(-6, 6), rng.randint(-6, 6)), rng)
            else:
                m = crop(x, ch)
            yield CHARS.index(ch), m, torch.from_numpy(a0), torch.from_numpy(a1)


def train(a):
    dev = "cuda"
    say = logger("syncnet")
    front = WhisperFeat().to(dev).eval()
    net = SyncNet().to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev))
        say(f"polazim od {a.init}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    dl = iter(DataLoader(Pairs("train", 0, aug=a.aug), batch_size=a.bs, num_workers=a.workers, pin_memory=True, prefetch_factor=4))
    vl = iter(DataLoader(Pairs("val", 5), batch_size=64, num_workers=4))
    out = MODELS / f"{a.out}.pt"
    say(f"start: batch {a.bs}, lr {a.lr}{' (cosine)' if a.cosine else ''}, augmentacija {a.aug}, -> {out.name}")
    t0, t_eval, step, hist, best = time.time(), time.time(), 0, [], 0.0
    while time.time() - t0 < a.hours * 3600:
        if a.cosine:
            frac = min(1.0, (time.time() - t0) / (a.hours * 3600))
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
        _, mouths, a0, a1 = next(dl)
        mouths, a0, a1 = mouths.to(dev), a0.to(dev), a1.to(dev)
        with torch.no_grad():
            m = front.logmel(torch.cat([a0, a1]))
        v = net.video(mouths)
        au = net.audio(m)
        logits = net.scale * v @ au.T                            # [B, 2B]
        loss = F.cross_entropy(logits, torch.arange(len(v), device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        hist.append((loss.item(), (logits.argmax(1) == torch.arange(len(v), device=dev)).float().mean().item()))
        if step % 200 == 0:
            m_ = np.mean(hist, 0)
            hist = []
            say(f"korak {step:6d}  {(time.time() - t0) / 3600:.2f} h  gubitak {m_[0]:.3f}  tačnost (od 128) {m_[1]:.3f}")
        if time.time() - t_eval > 1200 or time.time() - t0 >= a.hours * 3600:
            t_eval = time.time()
            net.eval()
            acc = []
            with torch.no_grad():
                for _ in range(10):
                    _, mouths, a0, a1 = next(vl)
                    v = net.video(mouths.to(dev))
                    au = net.audio(front.logmel(torch.cat([a0, a1]).to(dev)))
                    acc.append(((v @ au.T).argmax(1) == torch.arange(len(v), device=dev)).float().mean().item())
            net.train()
            va = float(np.mean(acc))
            say(f"  val tačnost {va:.3f} (slučajno {1 / 128:.3f})" + ("  <- sačuvano" if va > best else ""))
            if va > best:
                best = va
                torch.save(net.state_dict(), out)
    say(f"kraj: najbolja val tačnost {best:.3f}")


@torch.no_grad()
def val_accuracy(front, path, n_batches=60):
    """Accuracy among 128 on the same fixed validation pairs for every checkpoint (3840 pairs)."""
    net = SyncNet().cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cuda"))
    it = iter(DataLoader(Pairs("val", 12345, fixed=True), batch_size=64, num_workers=0))
    acc = []
    for _ in range(n_batches):
        _, mouths, a0, a1 = next(it)
        v = net.video(mouths.cuda())
        au = net.audio(front.logmel(torch.cat([a0, a1]).cuda()))
        acc.append(((v @ au.T).argmax(1) == torch.arange(len(v), device="cuda")).float().mean().item())
    return float(np.mean(acc))


def pick(a):
    """Measure models/syncnet.pt and every candidate on the same pairs; the best becomes models/syncnet.pt
    (the one it replaces is kept as syncnet_v1.pt)."""
    import shutil
    say = logger("syncnet")
    front = WhisperFeat().cuda().eval()
    cur = MODELS / "syncnet.pt"
    res = {"syncnet": val_accuracy(front, cur)}
    for c in a.cands:
        if (MODELS / f"{c}.pt").exists():
            res[c] = val_accuracy(front, MODELS / f"{c}.pt")
    say("izbor SyncNet-a, isti val parovi (3840): " + ", ".join(f"{k} {v:.3f}" for k, v in res.items()))
    best = max(res, key=res.get)
    if a.dry:
        say(f"(samo merenje) najbolji bi bio {best}")
        return
    if best != "syncnet":
        shutil.copy(cur, MODELS / "syncnet_v1.pt")
        shutil.copy(MODELS / f"{best}.pt", cur)
        say(f"najbolji je {best}: postaje syncnet.pt (stari sačuvan kao syncnet_v1.pt)")
    else:
        say("najbolji je postojeći syncnet.pt, ništa ne menjam")


def check(a):
    """Mean sync score of validation clips against their audio shifted -500..+500 ms (from the longer
    audio around the clip, not wrapped). The peak should sit at ~0 ms."""
    dev = "cuda"
    front = WhisperFeat().to(dev).eval()
    net = SyncNet().to(dev).eval()
    net.load_state_dict(torch.load(MODELS / "syncnet.pt", map_location=dev))
    offs = np.arange(-10, 11) * 0.05
    rng = random.Random(3)
    scores, n = np.zeros(len(offs)), 0
    for v in videos("val"):
        for _ in range(10):
            k = rng.randrange(20, v["frames"] - NF - 20)
            fr = []
            cap = cv2.VideoCapture(str(frames_path(v)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            fr = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(NF)]
            cap.release()
            x = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2).float()[None] / 255
            pcm = sf.read(str(audio_path(v)), dtype="float32")[0]
            s0 = int((k * 0.05 - A_BEFORE) * SR)
            with torch.no_grad():
                e = net.video(crop(x, v["character"]).to(dev))
                for i, o in enumerate(offs):
                    s = s0 + int(o * SR)
                    au = torch.from_numpy(pcm[s:s + A_LEN].copy())[None].to(dev)
                    scores[i] += (e @ net.audio(front.logmel(au)).T).item()
            n += 1
    for o, s in zip(offs, scores / n):
        print(f"pomak zvuka {o * 1000:+5.0f} ms: sličnost {s:.3f}" + ("  <- najveća" if s == (scores / n).max() else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "check", "pick"))
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--out", default="syncnet")
    ap.add_argument("--init", help="start from this checkpoint (fine-tune)")
    ap.add_argument("--cands", nargs="*", default=[], help="pick: candidate names in models/")
    ap.add_argument("--dry", action="store_true", help="pick: only measure, do not replace")
    a = ap.parse_args()
    {"train": train, "check": check, "pick": pick}[a.cmd](a)
