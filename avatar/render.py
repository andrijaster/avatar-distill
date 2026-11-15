"""Run the model on its own from audio only and compare with the teacher.

    python render.py --step models/step3_A.pt [--ae models/ae_gan.pt] [--limit 4] [--tag A]
        validation videos side by side: InfiniteTalk (teacher) | ours, original audio
        -> results/<tag>_<ch>_<lang>_<id8>.mp4, plus lip-sync numbers from our SyncNet for both
    python render.py --step ... --wav x.wav --char <character> --out y.mp4      # any 16 kHz audio
Offline version of the live schedule: latent j from the canon history and the Whisper window ending
0.6 s after 0.2 j s; frames 4j..4j+3 = dec(z_j, z_j+1, phase); AR(1) noise (0.9) as in training.
"""
import argparse
import subprocess
import time

import cv2
import numpy as np
import soundfile as sf
import torch

from config import (CHARS, DATA, FPS, HIST, LH, LW, MODELS, NPH, RESULTS, SR, W, H, frames_path, audio_path, hybrid_masks,
                    logger, teacher_path, videos)
from audio import WhisperFeat, features
from nets import A_BEFORE, A_LEN, NF, Decoder, SyncNet, make_step
from step import Stats
from syncnet import crop


class Avatar:
    """project=True: every new latent is drawn (its keyframe) and encoded again by the AE encoder before it goes
    into the history, so the model always continues from a latent of a real-looking frame and small errors
    cannot pile up over time (drift: fading colours, blotches after 10-30 s).
    step_ckpt "base.pt+m1.pt[,m2.pt][@alpha][~ema]": mouth = mean of the mouth models, mixed in with strength alpha
    (default 1) and smoothed over time (ema 0..1, share of the previous mouth correction; default 0).
    step_ckpt "base.pt+mouth.pt": hybrid. The base model (L1) runs the whole rollout and alone fills the history;
    the mouth model predicts the next latent from that same history and only its mouth region (soft mask) is used
    for drawing. The mouth model's output never goes back into the history, so its errors cannot pile up."""

    def __init__(self, step_ckpt, ae_ckpt, dev="cuda", project=False):
        self.dev, self.project = dev, project
        step_ckpt, _, own_ae = str(step_ckpt).partition("|")     # "step.pt|dec.pt": this decoder instead of ae_ckpt
        ae_ckpt = own_ae or ae_ckpt
        base, _, mouth = step_ckpt.partition("+")
        self.s, self.noise_dim = self._load(base)
        self.m, self.alpha, self.ema, self.smooth = None, 1.0, 0.0, 0
        if mouth:
            if "#" in mouth:                                      # #N: edge-keeping smoothing of the lips, strength N
                mouth, sm = mouth.split("#")
                self.smooth = int(sm)
            if "~" in mouth:
                mouth, e = mouth.split("~")
                self.ema = float(e)
            if "@" in mouth:
                mouth, al = mouth.split("@")
                self.alpha = float(al)
            ms = [self._load(x) for x in mouth.split(",")]
            self.m = [m for m, _ in ms]
            self.m_noise = max(n for _, n in ms)
            self.mask = hybrid_masks().to(dev)                    # [n_chars,1,LH,LW]: mouth and chin, feather ~2 latents
        self.feat_dim = max([self.s.feat_dim] + [m.feat_dim for m in (self.m or [])])
        dk = torch.load(ae_ckpt, map_location=dev)
        self.nph = dk["cfg"].get("nph", 4)
        self.d = Decoder(dk["cfg"]["dec"], nref=dk["cfg"].get("nref", 0), nph=self.nph).to(dev).eval()
        self.d.load_state_dict(dk["dec"])
        if project:
            from nets import Encoder
            self.e = Encoder().to(dev).eval()
            self.e.load_state_dict(dk["enc"])
        self.f = WhisperFeat().to(dev).eval()
        self.st = Stats(dev)

    def _load(self, path):
        ck = torch.load(path, map_location=self.dev)
        nd = ck.get("noise_dim", 0)
        s = make_step(ck["cfg"], nd).to(self.dev).eval()
        s.load_state_dict(ck["model"])
        return s, nd

    @torch.no_grad()
    def __call__(self, pcm, ci, seed=0, extra=None):
        """pcm 16 kHz mono -> frames [n,H,W,3] u8 (5 * nph fps). extra: [n_lat,40,k] extra conditioning channels for a
        model trained with feat_dim > 384 (zeros if not given)."""
        dev, st = self.dev, self.st
        n_lat = int(np.ceil(len(pcm) / SR * 5)) + 1
        feat = features(self.f, pcm, n_lat, dev)
        if self.feat_dim > feat.shape[-1]:
            k = self.feat_dim - feat.shape[-1]
            feat = np.concatenate([feat, extra if extra is not None else np.zeros((*feat.shape[:2], k), np.float32)], -1)
        feat = torch.from_numpy(feat).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        own = st.norm(st.canon[ci:ci + 1]).repeat(HIST, 1, 1, 1)
        c = torch.tensor([ci], device=dev)
        eps = torch.randn(1, self.noise_dim, device=dev, generator=g) if self.noise_dim else None
        em = torch.randn(1, self.m_noise, device=dev, generator=g) if self.m is not None and self.m_noise else None
        zs = []
        for j in range(n_lat):
            if self.noise_dim:
                eps = 0.9 * eps + 0.436 * torch.randn(1, self.noise_dim, device=dev, generator=g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = self.s(own[None], feat[j:j + 1], c, eps).float()[0]
                if self.project:                                  # back onto the latents of real frames
                    zr = st.raw(p[None])
                    key = self.d(zr, zr, torch.zeros(1, dtype=torch.long, device=dev), ci=c)
                    p = st.norm(self.e(key.float())[0].float())[0]
                draw = p
                if self.m is not None:                            # mouth from the mouth model, history stays base
                    if em is not None:
                        em = 0.9 * em + 0.436 * torch.randn(1, self.m_noise, device=dev, generator=g)
                    q = torch.stack([m(own[None], feat[j:j + 1], c, em if m.noise_dim else None).float()[0]
                                     for m in self.m]).mean(0)
                    corr = self.mask[ci] * (q - p)
                    if self.ema:
                        corr = corr if j == 0 else self.ema * prev_corr + (1 - self.ema) * corr
                    prev_corr = corr
                    draw = p + self.alpha * corr
            zs.append(st.raw(draw[None])[0])
            own = torch.cat([own[1:], p[None]])
        z = torch.stack(zs)
        out = []
        for i in range(0, n_lat - 1, 16):
            idx = torch.arange(i, min(i + 16, n_lat - 1), device=dev)
            za = z[idx].repeat_interleave(self.nph, 0)
            zb = z[idx + 1].repeat_interleave(self.nph, 0)
            ph = torch.arange(self.nph, device=dev).repeat(len(idx))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = self.d(za, zb, ph, ci=torch.full_like(ph, ci)).float()
            out.append((x.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy())
        frames = np.concatenate(out)[: int(len(pcm) / SR * 5 * self.nph)]
        if self.smooth:
            frames = self._smooth_lips(frames)
        return frames

    def _smooth_lips(self, frames):
        """Bilateral filter (keeps the edge of the open mouth, removes grain/specks on the lips) on the mouth box,
        mixed in with a soft mask."""
        y0, y1, x0, x1 = 350, 480, 110, 310
        mk = np.zeros((y1 - y0, x1 - x0), np.float32)
        mk[12:-12, 16:-16] = 1
        mk = cv2.GaussianBlur(mk, (0, 0), 6)[..., None]
        out = frames.copy()
        for f in out:
            r = f[y0:y1, x0:x1]
            sm = cv2.bilateralFilter(np.ascontiguousarray(r), 7, 6 * self.smooth, 4)
            f[y0:y1, x0:x1] = (r * (1 - mk) + sm * mk + 0.5).astype(np.uint8)
        return out


def label(f, text):
    f = f.copy()
    cv2.putText(f, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return f


def write(path, columns, wav):
    n = min(len(c) for c in columns)
    w = sum(c[0].shape[1] for c in columns)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{H}", "-r", str(FPS),
                          "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], stdin=subprocess.PIPE)
    for k in range(n):
        p.stdin.write(np.concatenate([c[k] for c in columns], 1).tobytes())
    p.stdin.close()
    p.wait()


class SyncJudge:
    """Our SyncNet as a meter: mean similarity of mouth windows to their audio at offsets -300..+300 ms."""

    def __init__(self, front, dev="cuda"):
        self.dev, self.front = dev, front
        self.net = SyncNet().to(dev).eval()
        self.net.load_state_dict(torch.load(MODELS / "syncnet.pt", map_location=dev))
        self.offs = np.arange(-6, 7) * 0.05

    @torch.no_grad()
    def __call__(self, frames, pcm, ch):
        sc = np.zeros(len(self.offs))
        n = 0
        for k in range(8, len(frames) - NF - 8, 10):
            x = torch.from_numpy(frames[k:k + NF]).permute(0, 3, 1, 2).float()[None].to(self.dev) / 255
            e = self.net.video(crop(x, ch))
            s0 = int((k * 0.05 - A_BEFORE) * SR)
            aus = []
            for o in self.offs:
                s = s0 + int(o * SR)
                if s < 0 or s + A_LEN > len(pcm):
                    break
                aus.append(pcm[s:s + A_LEN])
            if len(aus) < len(self.offs):
                continue
            a = self.net.audio(self.front.logmel(torch.from_numpy(np.stack(aus)).to(self.dev)))
            sc += (e @ a.T)[0].cpu().numpy()
            n += 1
        sc /= max(n, 1)
        return sc[len(self.offs) // 2], self.offs[int(sc.argmax())] * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--ae", default=str(MODELS / "ae_gan.pt"))
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--wav")
    ap.add_argument("--char", default=CHARS[0])
    ap.add_argument("--out")
    ap.add_argument("--retrack", action="store_true",
                    help="model learned on head-stabilised frames (stab.py): move ours back along the clip's real head "
                         "track, teacher from the original (unaligned) frames")
    ap.add_argument("--track-from", default="", help="with --wav: head track of this clip id (looped)")
    a = ap.parse_args()
    say = logger("render")
    av = Avatar(a.step, a.ae)
    if a.wav:
        pcm, sr = sf.read(a.wav, dtype="float32")
        pcm = pcm.mean(1) if pcm.ndim > 1 else pcm
        assert sr == SR, "16 kHz wav"
        fr = av(pcm, CHARS.index(a.char))
        if a.track_from:
            from stab import TRACK, retrack
            fr = retrack(fr, np.load((TRACK if NPH == 4 else DATA / f"track{FPS}") / f"{a.track_from}.npy"))
        write(a.out, [fr], a.wav)
        say(f"wrote {a.out}")
        return
    judge = SyncJudge(av.f)
    RESULTS.mkdir(parents=True, exist_ok=True)
    picked = []
    for ch in CHARS:
        for lang in ("sr", "en"):
            vs = sorted((v for v in videos("val") if v["character"] == ch and v["language"] == lang), key=lambda v: -v["seconds"])
            picked += vs[: max(1, a.limit // 4)]
    for v in picked:
        ch = v["character"]
        pcm = sf.read(str(audio_path(v)), dtype="float32")[0]
        t = time.perf_counter()
        ours = av(pcm, CHARS.index(ch))
        rtf = (time.perf_counter() - t) / (len(pcm) / SR)
        src = frames_path(v)
        if a.retrack:
            from stab import STAB_SRC, TRACK, retrack
            ours = retrack(ours, np.load((TRACK if NPH == 4 else DATA / f"track{FPS}") / f"{v['id']}.npy"))
            src = STAB_SRC / "data" / "frames" / f"{v['id']}.mp4" if NPH == 4 else teacher_path(v)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        teach = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        out = RESULTS / f"{a.tag or 'render'}_{ch}_{v['language']}_{v['id'][:8]}.mp4"
        write(out, [[label(f, "InfiniteTalk") for f in teach], [label(f, f"ours {a.tag}") for f in ours]], audio_path(v))
        if NPH != 4:                                # our SyncNet was trained on 20 fps mouth windows (eval_paper.py)
            say(f"{out.name}: {len(ours)} kadrova na {FPS} fps, RTF {rtf:.3f} (torch, offline)")
            continue
        s_t, o_t = judge(np.ascontiguousarray(teach), pcm, ch)
        s_o, o_o = judge(ours, pcm, ch)
        say(f"{out.name}: {len(ours)} kadrova, RTF {rtf:.3f} (torch, offline); sync InfiniteTalk {s_t:.3f} "
            f"(vrh {o_t:+.0f} ms) | naš {s_o:.3f} (vrh {o_o:+.0f} ms)")


if __name__ == "__main__":
    main()
