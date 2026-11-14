"""Evaluation for the paper: every validation clip of the root, several model specs, one set of metrics.

    python eval_paper.py --name covek --spec "S1=models/step.pt" "REC=models/step.pt+models/step3_M_last.pt|models/dec_REC.pt"
                         [--retrack] [--ae-ceiling models/ae_gan.pt] [--max-clips 0]
-> results/paper/<name>.json: per spec, per clip and per character (mean over clips, FID / FD over all frames)

Ours is generated free-running from the clip's audio only (canon start, no teacher frame), and with --retrack moved
back along the clip's own head track, so it is spatially aligned with the teacher (InfiniteTalk) frame by frame
except where the model decides (mouth, eyes, expression). Metrics (teacher = reference):
  psnr, ssim, lpips (AlexNet)       full frame, every 4th frame
  sharp_face, sharp_mouth           Laplacian variance ours / teacher in the head / mouth box (median over frames)
  sharp_keep                        sharp_face of the last third / first third (stability over the clip)
  sync, sync_off                    SyncNet (ours, trained on the teacher data) confidence and its best offset (ms)
  lip_r                             Pearson r of the mouth-openness signals (dark area in the mouth box) ours vs teacher
  mouth_dyn                         mean |frame difference| in the mouth box, ours / teacher
  flicker_eyes                      mean |2nd temporal difference| in the eye box, ours / teacher
  id_cos                            cosine of DINOv3-B embeddings of the head box, ours vs teacher at the same time
  fid, fd_dino                      Frechet distance (Inception pool3 / DINOv3-B) ours vs teacher frames, every 5th frame
  rtf                               generation time / audio time (PyTorch, one H200, offline)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import linalg

from config import CHARS, DATA, FPS, MODELS, NPH, REGIONS, RESULTS, ROOT, SR, WIN, audio_path, frames_path, px, teacher_path, videos
from render import Avatar, SyncJudge

sys.path.insert(0, os.path.join(os.environ.get("AV_CACHE", "work/cache"), "pylib"))   # optional extra packages (timm)


def read_video(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def read_ext(path, n):
    """Another method's output video -> [n,H,W,3] RGB at 20 fps and 416x720 (ffmpeg resample; padded by repeating
    the last frame if shorter)."""
    import subprocess
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=20,scale=416:720:flags=lanczos",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 720, 416, 3)
    if len(fr) < n:
        fr = np.concatenate([fr, np.repeat(fr[-1:], n - len(fr), 0)])
    return np.ascontiguousarray(fr[:n])


def lap(a):
    return cv2.Laplacian(cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()


def ssim(x, y):                                   # x, y [B,3,H,W] 0..1, Gaussian 11x11, sigma 1.5, mean over RGB
    g = torch.exp(-(torch.arange(11, device=x.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    g = (g[:, None] * g[None]) / g.sum() ** 2
    w = g[None, None].repeat(3, 1, 1, 1)
    f = lambda t: F.conv2d(t, w, groups=3)
    mx, my = f(x), f(y)
    sx, sy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sx + sy + c2))).mean((1, 2, 3))


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(cs).all():
        off = np.eye(len(s1)) * 1e-6
        cs = linalg.sqrtm((s1 + off) @ (s2 + off))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


class Meters:
    def __init__(self, dev):
        import lpips
        from pytorch_fid.inception import InceptionV3
        from ddisc import backbone
        self.dev = dev
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        self.inc = InceptionV3([3]).to(dev).eval()
        self.dino = backbone("base").to(dev).eval()

    @torch.no_grad()
    def feats(self, fr, box):
        """Inception pool3 of the whole frame, DINOv3-B embedding of the head box; fr [n,H,W,3] u8."""
        y0, y1, x0, x1 = box
        inc, dno = [], []
        for i in range(0, len(fr), 64):
            x = torch.from_numpy(fr[i:i + 64]).to(self.dev).permute(0, 3, 1, 2).float() / 255
            inc.append(self.inc(x)[0].flatten(1).cpu())
            h = F.interpolate(x[:, :, y0:y1, x0:x1], size=(224, 224), mode="bilinear", align_corners=False)
            h = (h - torch.tensor([0.485, 0.456, 0.406], device=self.dev)[:, None, None]) / torch.tensor(
                [0.229, 0.224, 0.225], device=self.dev)[:, None, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dno.append(self.dino(h).float().cpu())
        return torch.cat(inc).numpy(), torch.cat(dno).numpy()

    @torch.no_grad()
    def paired(self, T, O):
        ps, ss, ls = [], [], []
        for i in range(0, len(T), 4 * 16):
            idx = np.arange(i, min(i + 64, len(T)), 4)
            t = torch.from_numpy(T[idx]).to(self.dev).permute(0, 3, 1, 2).float() / 255
            o = torch.from_numpy(O[idx]).to(self.dev).permute(0, 3, 1, 2).float() / 255
            ps += (10 * torch.log10(1 / ((t - o) ** 2).mean((1, 2, 3)).clamp_min(1e-10))).tolist()
            ss += ssim(t, o).tolist()
            ls += self.lp(o * 2 - 1, t * 2 - 1).flatten().tolist()
        return float(np.mean(ps)), float(np.mean(ss)), float(np.mean(ls))


def openness(m, thr):
    return (m.mean(-1) < thr).mean((1, 2))


def clip_metrics(T, O, ch, meters, judge, pcm):
    hy0, hy1, hx0, hx1 = px(REGIONS[ch]["head"])
    my0, my1, mx0, mx1 = px(REGIONS[ch]["mouth"])
    ey0, ey1, ex0, ex1 = px(REGIONS[ch]["eyes"])
    n = min(len(T), len(O))
    T, O = T[:n], O[:n]
    k = np.arange(0, n, 2)
    sf_ = np.array([lap(O[i, hy0:hy1, hx0:hx1]) / max(lap(T[i, hy0:hy1, hx0:hx1]), 1e-6) for i in k])
    sm_ = np.array([lap(O[i, my0:my1, mx0:mx1]) / max(lap(T[i, my0:my1, mx0:mx1]), 1e-6) for i in k])
    third = len(sf_) // 3
    mt, mo = T[:, my0:my1, mx0:mx1].astype(np.float32), O[:, my0:my1, mx0:mx1].astype(np.float32)
    thr = np.percentile(mt.mean(-1), 25)
    ot, oo = openness(mt, thr), openness(mo, thr)
    et, eo = T[:, ey0:ey1, ex0:ex1].astype(np.float32), O[:, ey0:ey1, ex0:ex1].astype(np.float32)
    fl = lambda a: np.abs(a[2:] - 2 * a[1:-1] + a[:-2]).mean()
    p, s, l = meters.paired(T, O)
    # SyncNet was trained on 20 fps windows: of every five 25 fps frames it gets the four the 20 fps video kept
    k20 = np.arange(n) if NPH == 4 else np.flatnonzero(np.arange(n) % 5 != 2)
    sc, off = judge(np.ascontiguousarray(O[k20]), pcm, ch)
    st, ot_ = judge(np.ascontiguousarray(T[k20]), pcm, ch)
    sel = np.arange(0, n, 5)
    fi_t, fd_t = meters.feats(T[sel], (hy0, hy1, hx0, hx1))
    fi_o, fd_o = meters.feats(O[sel], (hy0, hy1, hx0, hx1))
    cos = (fd_t * fd_o).sum(1) / (np.linalg.norm(fd_t, axis=1) * np.linalg.norm(fd_o, axis=1))
    m = dict(frames=int(n), psnr=p, ssim=s, lpips=l, sharp_face=float(np.median(sf_)), sharp_mouth=float(np.median(sm_)),
             sharp_keep=float(np.median(sf_[-third:]) / max(np.median(sf_[:third]), 1e-6)),
             sync=float(sc), sync_off=float(off), sync_teacher=float(st),
             lip_r=float(np.corrcoef(ot, oo)[0, 1]) if ot.std() > 0 and oo.std() > 0 else 0.0,
             mouth_dyn=float(np.abs(np.diff(mo, axis=0)).mean() / max(np.abs(np.diff(mt, axis=0)).mean(), 1e-6)),
             flicker_eyes=float(fl(eo) / max(fl(et), 1e-6)), id_cos=float(cos.mean()))
    return m, (fi_t, fi_o, fd_t, fd_o)


@torch.no_grad()
def ae_recon(path, aligned, dev, ci):
    """Teacher frames through the autoencoder (one latent per keyframe, all frames decoded): the ceiling."""
    from nets import Decoder, Encoder
    dk = torch.load(path, map_location=dev)
    e = Encoder(win=WIN).to(dev).eval()
    e.load_state_dict(dk["enc"])
    d = Decoder(dk["cfg"]["dec"], nref=dk["cfg"].get("nref", 0), nph=NPH).to(dev).eval()
    d.load_state_dict(dk["dec"], strict=False)
    P = WIN // 2
    n_lat = (len(aligned) - 1) // NPH + 1
    idx = (NPH * np.arange(n_lat)[:, None] + np.arange(-P, P + 1)[None]).clip(0, len(aligned) - 1)
    zs = []
    for i in range(0, n_lat, 16):
        x = torch.from_numpy(aligned[idx[i:i + 16]]).to(dev).permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs.append(e(x)[0].float())
    z = torch.cat(zs)
    out = []
    for i in range(0, len(z) - 1, 16):
        idx_ = torch.arange(i, min(i + 16, len(z) - 1), device=dev)
        ph = torch.arange(NPH, device=dev).repeat(len(idx_))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = d(z[idx_].repeat_interleave(NPH, 0), z[idx_ + 1].repeat_interleave(NPH, 0), ph,
                  ci=torch.full_like(ph, ci) if d.nref else None).float()
        out.append((x.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--spec", nargs="+", required=True, help='"label=step spec" (paths relative to the root)')
    ap.add_argument("--retrack", action="store_true")
    ap.add_argument("--ae-ceiling", default="", help="autoencoder checkpoint: add an 'AE' row (teacher through the AE)")
    ap.add_argument("--max-clips", type=int, default=0, help="per character (0 = all validation clips)")
    ap.add_argument("--clips", default="", help="only these clip ids (comma list)")
    a = ap.parse_args()
    dev = "cuda"
    out = RESULTS / "paper"
    out.mkdir(parents=True, exist_ok=True)
    meters = Meters(dev)
    rel = lambda s: s if s.startswith("ext:") else "|".join("+".join(",".join(str(ROOT / q) if not q.startswith("/") and q else q
                                               for q in part.split(",")) for part in seg.split("+"))
                             for seg in s.split("|"))
    specs = [(lab, rel(sp)) for lab, sp in (x.split("=", 1) for x in a.spec)]
    if a.ae_ceiling:
        specs.append(("AE", "AE"))
    vs = [v for v in videos("val") if v["character"] in CHARS]
    if a.clips:
        keep = set(a.clips.split(","))
        vs = [v for v in vs if v["id"] in keep]
    if a.max_clips:
        vs = [v for ch in CHARS for v in [w for w in vs if w["character"] == ch][:a.max_clips]]
    res = {lab: dict(clips={}, chars={}) for lab, _ in specs}
    feats = {lab: {ch: [[], [], [], []] for ch in CHARS} for lab, _ in specs}
    avs = {}
    from audio import WhisperFeat
    judge = SyncJudge(WhisperFeat().to(dev).eval())
    for v in vs:
        ch, ci = v["character"], CHARS.index(v["character"])
        pcm = sf.read(str(audio_path(v)), dtype="float32")[0]
        pcm = pcm.mean(1) if pcm.ndim > 1 else pcm
        if a.retrack:
            from stab import STAB_SRC, TRACK, retrack
            T = read_video(STAB_SRC / "data" / "frames" / f"{v['id']}.mp4" if NPH == 4 else teacher_path(v))
            trk = np.load((TRACK if NPH == 4 else DATA / f"track{FPS}") / f"{v['id']}.npy")
        else:
            T = read_video(frames_path(v))
        for lab, sp in specs:
            t0 = time.perf_counter()
            if sp.startswith("ext:"):                   # another method's videos: <dir>/<clip id>.mp4 (+ timing.json)
                from pathlib import Path as _P
                d = _P(sp[4:].split("|")[0].replace(str(ROOT) + "/", "", 1)) if not sp[4:].startswith("/") else _P(sp[4:])
                O = read_ext(d / f"{v['id']}.mp4", len(T))
                tj = d / "timing.json"
                tm = json.loads(tj.read_text()).get(v["id"]) if tj.exists() else None
                rtf_ext = (tm / (len(pcm) / SR)) if tm else float("nan")
            elif sp == "AE":
                O = ae_recon(ROOT / a.ae_ceiling, read_video(frames_path(v)), dev, ci)
            else:
                if lab not in avs:
                    avs[lab] = Avatar(sp, str(MODELS / "ae_gan.pt"))
                O = avs[lab](pcm, ci)
            rtf = (time.perf_counter() - t0) / (len(pcm) / SR)
            if sp.startswith("ext:"):
                rtf = rtf_ext
            elif a.retrack:
                O = retrack(O, trk)
            m, fs = clip_metrics(T, O, ch, meters, judge, pcm)
            m["rtf"] = rtf
            res[lab]["clips"][v["id"]] = dict(m, character=ch, language=v["language"])
            for k in range(4):
                feats[lab][ch][k].append(fs[k])
            print(f"{lab:6s} {ch:7s} {v['language']} {v['id'][:8]} " + " ".join(
                f"{k} {x:.3f}" for k, x in m.items() if k != "frames"), flush=True)
            del O
        del T
    for lab, _ in specs:
        for ch in CHARS:
            cl = [c for c in res[lab]["clips"].values() if c["character"] == ch]
            if not cl:
                continue
            w = np.array([c["frames"] for c in cl], float)
            agg = {k: float(np.average([c[k] for c in cl], weights=w)) for k in cl[0] if k not in ("character", "language")}
            agg["frames"] = int(w.sum())
            agg["clips"] = len(cl)
            fi_t, fi_o, fd_t, fd_o = (np.concatenate(x) for x in feats[lab][ch])
            agg["fid"] = frechet(fi_t, fi_o)
            agg["fd_dino"] = frechet(fd_t, fd_o)
            res[lab]["chars"][ch] = agg
            print(f"== {lab} {ch}: " + " ".join(f"{k} {x:.3f}" for k, x in agg.items()), flush=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
