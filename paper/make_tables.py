"""All tables of the paper from the evaluation files in data/ (eval_paper.py outputs and measurement notes).
    python make_tables.py      -> tables/*.tex
"""
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(__file__), "data")
T = os.path.join(os.path.dirname(__file__), "tables")
os.makedirs(T, exist_ok=True)
NAME = {"covek": "Man", "zena": "Woman", "cgi": "CGI", "anime": "Anime", "rastko": "Presenter M", "milica": "Presenter F"}
CH4 = ["covek", "zena", "cgi", "anime"]


def load(rel):
    p = os.path.join(D, rel)
    d = json.load(open(p)) if os.path.exists(p) else {}
    if "M" in d and "S1M" not in d:          # the 25 fps window-encoder runs name the mouth-expert stage "M"
        d["S1M"] = d["M"]
    return d


def get(rel, lab, ch):
    return load(rel).get(lab, {}).get("chars", {}).get(ch)


def fmt(v, d):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def table(cols, groups, best_excl=("AE",)):
    """cols: [(key, header, decimals, +1 higher better / -1 lower better / 0 none)];
    groups: [(group title or None, [(row label, metrics dict or None, tag)])] -> body lines with best in bold."""
    out = []
    for title, rows in groups:
        if title:
            out.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for lab, m, tag in rows:
            cells = []
            for k, h, d, s in cols:
                v = None if m is None else m.get(k)
                txt = fmt(v, d)
                cand = [r[1].get(k) for r in rows if r[1] is not None and r[2] not in best_excl and r[1].get(k) is not None]
                if s and v is not None and tag not in best_excl and cand:
                    b = max(cand) if s > 0 else min(cand)
                    if abs(v - b) < 10 ** -d / 2:
                        txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            out.append(f"{lab} & " + " & ".join(cells) + "\\\\")
        out.append("\\midrule")
    return "\n".join(out[:-1])


def head(cols):
    return " & ".join(h + ("\\up" if s > 0 else "\\down" if s < 0 else "") for _, h, _, s in cols)


def write(name, s):
    open(os.path.join(T, name), "w").write(s + "\n")


# ------------------------------------------------------------------ which files hold what
V2 = all(os.path.exists(os.path.join(D, f"stab2_{c}/results/paper/{c}.json")) for c in CH4)
MAIN = {c: (f"stab2_{c}/results/paper/{c}.json" if V2 else f"stab_{c}/results/paper/{c}.json") for c in CH4}
W5 = all(os.path.exists(os.path.join(D, f"win5/win5_{c}.json")) for c in CH4)
if W5:                                       # final recipe: window encoder at the teacher's 25 fps
    MAIN = {c: f"win5/win5_{c}.json" for c in CH4}

# ------------------------------------------------------------------ data
idx = {"milica": (423, 7.24, 18, 0.34), "rastko": (419, 7.57, 18, 0.36), "covek": (202, 3.83, 8, 0.16),
       "zena": (233, 3.82, 10, 0.15), "cgi": (203, 3.87, 8, 0.16), "anime": (234, 3.84, 10, 0.18)}
src = {"milica": "photograph", "rastko": "photograph", "covek": "RealVisXL", "zena": "RealVisXL", "cgi": "SDXL",
       "anime": "Animagine XL 4"}
wander = {"covek": (7.41, 4.90), "zena": (6.22, 5.04), "cgi": (9.20, 6.52), "anime": (14.07, 6.97)}
rows = []
for c in ["rastko", "milica"] + CH4:
    n, h, nv, hv = idx[c]
    w = f"{wander[c][0]:.1f} $\\rightarrow$ {wander[c][1]:.1f}" if c in wander else "--"
    rows.append(f"{NAME[c]} & {src[c]} & {n} / {h:.2f} & {nv} / {hv:.2f} & {w}\\\\")
write("data.tex", r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}
\caption{Teacher data per character (InfiniteTalk renders, Serbian + English, 25\,fps, $416\times720$). Wander: mean
absolute deviation of a frame from the clip's mean frame (upper two thirds, 0--255) before $\rightarrow$ after head
stabilisation.}\label{tab:data}
\resizebox{\columnwidth}{!}{\begin{tabular}{llccc}\toprule
Character & Still image & Train clips / h & Val clips / h & Wander\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ------------------------------------------------------------------ main results
cols = [("sharp_face", "Sharp$_f$", 2, 1), ("sharp_mouth", "Sharp$_m$", 2, 1), ("fid", "FID", 1, -1),
        ("fd_dino", "FD$_\\text{DINO}$", 2, -1), ("lpips", "LPIPS", 3, -1), ("psnr", "PSNR", 1, 1), ("ssim", "SSIM", 3, 1),
        ("sync", "Sync", 3, 1), ("lip_r", "Lip-r", 2, 1), ("mouth_dyn", "Dyn", 2, 0), ("id_cos", "ID", 3, 1),
        ("sharp_keep", "Keep", 2, 0)]
groups = []
for c in CH4:
    f = MAIN[c]
    t = get(f, "S1", c)
    full = get(f, "REC", c)
    rows = [("AE (teacher through AE)", get(f, "AE", c), "AE"), ("S1: stabilised L1", t, ""),
            ("+ mouth expert", get(f, "S1M", c), ""), ("+ reference decoder (full recipe)", full, "")]
    st = (t or {}).get("sync_teacher")
    groups.append((f"{NAME[c]} (teacher Sync {fmt(st, 3)})", rows))
avg = {}
for lab in ("S1", "S1M", "REC"):
    ms = [get(MAIN[c], lab, c) for c in CH4]
    if all(ms):
        avg[lab] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0] if isinstance(ms[0][k], (int, float))}
if len(avg) == 3:
    groups.append(("Mean over the four characters", [("S1", avg["S1"], ""), ("+ mouth expert", avg["S1M"], ""),
                                                       ("full recipe", avg["REC"], "")]))
write("main.tex", r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3.2pt}
\caption{Recipe stages on the four new characters, all validation clips, free-running from audio. Sharp$_{f/m}$:
detail of the head / mouth box relative to the teacher (1 = teacher). FID on whole frames, FD$_\text{DINO}$ on the
head box. Sync: SyncNet confidence (teacher value in the group title). Lip-r: correlation of mouth opening with
the teacher. Dyn: mouth motion relative to the teacher. ID: DINOv3 cosine similarity to the teacher. Keep: detail
in the last third of a clip relative to the first. Best student row in bold.}\label{tab:main}
\resizebox{\textwidth}{!}{\begin{tabular}{l""" + "c" * len(cols) + r"""}\toprule
Model & """ + head(cols) + r"""\\\midrule
""" + table(cols, groups) + r"""
\bottomrule\end{tabular}}\end{table*}""")

# ------------------------------------------------------------------ stabilisation / per-character
cols_s = [("sharp_face", "Sharp$_f$", 2, 1), ("fid", "FID", 1, -1), ("fd_dino", "FD$_\\text{DINO}$", 2, -1),
          ("lpips", "LPIPS", 3, -1), ("sync", "Sync", 3, 1), ("lip_r", "Lip-r", 2, 1), ("mouth_dyn", "Dyn", 2, 0)]
groups = []
for c, un in (("covek", "newroot_covek/results/paper/covek_unal.json"), ("anime", "newroot_anime/results/paper/anime_unal.json")):
    rows = [("joint L1, raw frames", get("newroot/results/paper/joint.json", "L1joint", c), ""),
            ("per-character L1, raw", get(un, "L1u", c), ""),
            ("per-character L1, stabilised (bilinear)", get(f"stab_{c}/results/paper/{c}.json", "S1", c), "")]
    if V2:
        rows.append(("per-character L1, stabilised (Lanczos)", get(f"stab2_{c}/results/paper/{c}.json", "S1", c), ""))
    groups.append((NAME[c], rows))
rows = [(f"joint L1 ({NAME[c]})", get("newroot/results/paper/joint.json", "L1joint", c), "") for c in ("zena", "cgi")]
write("stab.tex", r"""\begin{table}[tb]\centering\small\setlength{\tabcolsep}{2.6pt}
\caption{L1 step models on raw and on stabilised frames (autoencoder decoder, no mouth expert).}\label{tab:stab}
\resizebox{\columnwidth}{!}{\begin{tabular}{l""" + "c" * len(cols_s) + r"""}\toprule
Model & """ + head(cols_s) + r"""\\\midrule
""" + table(cols_s, groups) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ------------------------------------------------------------------ decoder ablation (man)
cols_d = [("sharp_face", "Sharp$_f$", 2, 1), ("sharp_mouth", "Sharp$_m$", 2, 1), ("fid", "FID", 1, -1),
          ("fd_dino", "FD$_\\text{DINO}$", 2, -1), ("lpips", "LPIPS", 3, -1), ("sync", "Sync", 3, 1),
          ("flicker_eyes", "Flick.", 2, 0)]
f1, f2, f0 = "stab_covek/results/paper/covek_dec1.json", "stab_covek/results/paper/covek_dec2.json", "stab_covek/results/paper/covek.json"
dec = [("No decoder fine-tuning", [("S1 (AE decoder)", get(f0, "S1", "covek"), ""), ("+ mouth expert (AE decoder)", get(f0, "S1M", "covek"), "")]),
       ("Decoder on L1 latents (3 h)", [("RR: + reference image", get(f1, "RR", "covek"), ""),
                                         ("RRG: + PatchGAN 0.1", get(f1, "RRG", "covek"), "")]),
       ("Decoder on hybrid latents, staged", [("RR3 ($+$2.5 h)", get(f1, "RR3", "covek"), ""),
                                              ("RRG3 ($+$2.5 h)", get(f1, "RRG3", "covek"), ""),
                                              ("G3U: PatchGAN 0.3 + mouth D ($+$3 h)", get(f1, "G3U", "covek"), ""),
                                              ("GQ3: PatchGAN, R1, no SN ($+$3 h)", get(f2, "GQ3", "covek"), ""),
                                              ("DS1: DINOv3-S 0.1/0.05 ($+$3 h)", get(f2, "DS1", "covek"), ""),
                                              ("DB1: DINOv3-B 0.1/0.05 ($+$3 h)", get(f2, "DB1", "covek"), ""),
                                              ("DS3: DINOv3-S 0.3/0.15 ($+$3 h)", get(f2, "DS3", "covek"), ""),
                                              ("DB3: DINOv3-B 0.3/0.15 ($+$3 h)", get(f2, "DB3", "covek"), ""),
                                              ("DB3 + temporal loss ($+$2 h)", get(f0, "TT", "covek"), ""),
                                              ("MD: DINOv3 in the mouth expert, DB3 decoder", get(f2, "MD", "covek"), "")]),
       ("One stage (4 h from the AE)", [("REC: DB3 settings", get(f0, "REC", "covek"), "")])]
write("dec.tex", r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{6pt}
\caption{Decoder ablation on the Man (same S1; mouth expert from RR3 on). Staged rows continue from the row
above them (RR3 from RR, RRG3 from RRG, G3U/GQ3 from RRG3, D* from G3U). Weights: head / mouth discriminator.
Flick.: second temporal difference in the eye box relative to the teacher.}\label{tab:dec}
\begin{tabular}{l""" + "c" * len(cols_d) + r"""}\toprule
Decoder & """ + head(cols_d) + r"""\\\midrule
""" + table(cols_d, dec) + r"""
\bottomrule\end{tabular}\end{table*}""")

# ------------------------------------------------------------------ interpolation
interp = {"bilinear": (0.628, 0.478, 42.83), "bicubic": (0.894, 0.858, 50.31), "Lanczos": (0.947, 0.929, 53.42)}
rows = [f"{k} & {a:.2f} & {b:.2f} & {p:.1f}\\\\" for k, (a, b, p) in interp.items()]
extra = ""
if V2:
    r = []
    for c in CH4:
        a, b = get(f"stab_{c}/results/paper/{c}.json", "REC", c), get(f"stab2_{c}/results/paper/{c}.json", "REC", c)
        if a and b:
            r.append(f"{NAME[c]} & {a['sharp_face']:.2f} $\\rightarrow$ {b['sharp_face']:.2f} & "
                     f"{a['fid']:.1f} $\\rightarrow$ {b['fid']:.1f} & {a['fd_dino']:.2f} $\\rightarrow$ {b['fd_dino']:.2f}\\\\")
    extra = (r"\midrule\multicolumn{4}{l}{\emph{Full recipe trained on bilinear $\rightarrow$ Lanczos aligned frames}}\\"
             "\n& Sharp$_f$\\up & FID\\down & FD$_\\text{DINO}$\\down\\\\\n" + "\n".join(r))
write("interp.tex", r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Interpolation of the stabilisation warps, measured on 324 teacher frames of the four new characters with
their real head tracks: detail kept after aligning, after aligning and moving back, and PSNR of the round trip.}
\label{tab:interp}
\begin{tabular}{lccc}\toprule
Interpolation & Aligned & Round trip & PSNR (dB)\\\midrule
""" + "\n".join(rows) + extra + r"""
\bottomrule\end{tabular}\end{table}""")

# sentence for the interpolation paragraph: states which warps the reported models were trained with
if V2:
    note = (r"\Cref{tab:main} reports models trained on Lanczos-aligned frames; the lower block of \cref{tab:interp} "
            r"compares them with the same recipe on bilinearly aligned frames, which the ablations in "
            r"\cref{tab:stab,tab:dec} use.")
else:
    note = r"The models reported in \cref{tab:main,tab:stab,tab:dec} were trained with bilinear warps."
write("warp_note.tex", note)

# ------------------------------------------------------------------ regions
reg = {"covek": (0.67, 0.74, 0.83), "zena": (0.81, 0.67, 0.83), "cgi": (0.74, 0.67, 0.96), "anime": (0.37, 0.57, 0.91)}
rows = [f"{NAME[c]} & {m:.2f} & {e:.2f} & {h:.2f}\\\\" for c, (m, e, h) in reg.items()]
mean = np.mean(list(reg.values()), 0)
write("regions.tex", r"""\begin{table}[t]\centering\small
\caption{Automatic regions: intersection over union with hand-placed boxes (boxes of $10\times19$, $12\times28$ and
$38\times44$ latent cells; one cell = 8\,px).}\label{tab:regions}
\begin{tabular}{lccc}\toprule
Character & Mouth & Eyes & Head\\\midrule
""" + "\n".join(rows) + f"\n\\midrule Mean & {mean[0]:.2f} & {mean[1]:.2f} & {mean[2]:.2f}\\\\" + r"""
\bottomrule\end{tabular}\end{table}""")

# ------------------------------------------------------------------ presenters
fm = "results/paper/mr.json"
groups = []
for c in ("rastko", "milica"):
    groups.append((f"{NAME[c]} (teacher Sync {fmt((get(fm, 'L1', c) or {}).get('sync_teacher'), 3)})",
                   [("AE", get(fm, "AE", c), "AE"), ("L1", get(fm, "L1", c), ""), ("+ mouth expert", get(fm, "L1M", c), ""),
                    ("+ decoder on hybrid latents", get(fm, "FINAL", c), "")]))
write("mr.tex", r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3.2pt}
\caption{Studio presenters (earlier recipe: raw frames, decoder fine-tuned with L1/LPIPS only), same protocol and
columns as \cref{tab:main}.}\label{tab:mr}
\resizebox{\textwidth}{!}{\begin{tabular}{l""" + "c" * len(cols) + r"""}\toprule
Model & """ + head(cols) + r"""\\\midrule
""" + table(cols, groups) + r"""
\bottomrule\end{tabular}}\end{table*}""")

# ------------------------------------------------------------------ speed
rt = [get(MAIN[c], "REC", c)["rtf"] for c in CH4 if get(MAIN[c], "REC", c)]
rtf = float(np.mean(rt)) if rt else 0.064
write("rtf_inline.tex", f"about {1 / rtf:.0f}$\\times$ real time\\ ")
write("speed.tex", r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}
\caption{Size and speed. RTF: generation time / audio duration (lower is faster).}\label{tab:speed}
\begin{tabular}{lr}\toprule
Component & Parameters\\\midrule
Whisper-tiny encoder (audio) & 7.7\,M\\
Step model (S1) & 6.6\,M\\
Mouth expert & 6.6\,M\\
Decoder (+ reference branch) & 0.62\,M + 0.02\,M\\
\midrule
\multicolumn{2}{l}{\emph{Speed}}\\
PyTorch, H200, batch 1, RTF & """ + f"{rtf:.3f}" + r"""\\
TensorRT, H200, per latent (4 frames) & 3.5--3.9\,ms\\
Real-time streams, RTX A6000 / H200 & 44 / 56\\
Teacher (InfiniteTalk), H200, RTF & $\approx$7.5\\
\bottomrule\end{tabular}\end{table}""")
print("tables written; v2 data:", V2)


# ------------------------------------------------------------------ appendix: per language
def by_lang(rel, lab, ch):
    r = load(rel).get(lab, {}).get("clips", {})
    out = {}
    for lang in ("sr", "en"):
        cl = [c for c in r.values() if c["character"] == ch and c["language"] == lang]
        if cl:
            w = np.array([c["frames"] for c in cl], float)
            out[lang] = {k: float(np.average([c[k] for c in cl], weights=w)) for k in cl[0]
                         if isinstance(cl[0][k], (int, float))}
            out[lang]["n"] = len(cl)
            out[lang]["sec"] = float(w.sum() / 20)
    return out


cols_l = [("sharp_face", "Sharp$_f$", 2, 1), ("sharp_mouth", "Sharp$_m$", 2, 1), ("lpips", "LPIPS", 3, -1),
          ("ssim", "SSIM", 3, 1), ("sync", "Sync", 3, 1), ("sync_teacher", "Sync$_T$", 3, 0), ("lip_r", "Lip-r", 2, 1),
          ("mouth_dyn", "Dyn", 2, 0), ("flicker_eyes", "Flick.", 2, 0), ("id_cos", "ID", 3, 1)]
lines = []
for c in CH4:
    for lang, ln in (("sr", "Serbian"), ("en", "English")):
        rows = []
        for lab, nm in (("S1", "S1"), ("S1M", "+ mouth expert"), ("REC", "full recipe")):
            m = by_lang(MAIN[c], lab, c).get(lang)
            rows.append((nm, m, ""))
        info = by_lang(MAIN[c], "S1", c).get(lang, {})
        lines.append((f"{NAME[c]}, {ln} ({info.get('n', 0)} clips, {info.get('sec', 0) / 60:.1f} min)", rows))
for c in ("rastko", "milica"):
    for lang, ln in (("sr", "Serbian"), ("en", "English")):
        rows = [(nm, by_lang("results/paper/mr.json", lab, c).get(lang), "") for lab, nm in
                (("L1", "L1"), ("L1M", "+ mouth expert"), ("FINAL", "+ decoder on hybrid latents"))]
        info = by_lang("results/paper/mr.json", "L1", c).get(lang, {})
        lines.append((f"{NAME[c]}, {ln} ({info.get('n', 0)} clips, {info.get('sec', 0) / 60:.1f} min)", rows))
write("lang.tex", r"""\begin{table*}[tp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Results per language (all validation clips of each character and language). Sync$_T$: the teacher's
own SyncNet confidence on the same clips. The presenters use the earlier recipe of \cref{tab:mr}.}\label{tab:lang}
\begin{tabular}{l""" + "c" * len(cols_l) + r"""}\toprule
Model & """ + head(cols_l) + r"""\\\midrule
""" + table(cols_l, lines) + r"""
\bottomrule\end{tabular}\end{table*}""")

# ------------------------------------------------------------------ appendix: spread over clips
cols_v = [("sharp_face", "Sharp$_f$"), ("sharp_mouth", "Sharp$_m$"), ("lpips", "LPIPS"), ("sync", "Sync"), ("lip_r", "Lip-r")]
rows = []
for c in CH4:
    for lab, nm in (("S1", "S1"), ("S1M", "+ mouth expert"), ("REC", "full recipe")):
        cl = [x for x in load(MAIN[c]).get(lab, {}).get("clips", {}).values()]
        if not cl:
            continue
        cells = [f"{np.mean([x[k] for x in cl]):.3f} $\\pm$ {np.std([x[k] for x in cl]):.3f}" for k, _ in cols_v]
        rows.append(f"{NAME[c]} & {nm} & {len(cl)} & " + " & ".join(cells) + "\\\\")
    rows.append("\\midrule")
write("spread.tex", r"""\begin{table*}[tp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Mean $\pm$ standard deviation over validation clips (unweighted).}\label{tab:spread}
\begin{tabular}{llc""" + "c" * len(cols_v) + r"""}\toprule
Character & Model & Clips & """ + " & ".join(h for _, h in cols_v) + r"""\\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}\end{table*}""")
print("appendix tables written")

# ------------------------------------------------------------------ open-source baselines (only when evaluated)
# data/baselines/baselines_<char>.json: eval_paper.py on 2 held-out clips per character ("Ours" + one label per method);
# data/baselines/timing_<Label>.json: clip id -> generation seconds; data/baselines/lse.json: public SyncNet (LSE-C/D).
BKIND = {"Teacher": "--", "Ours": "audio + still", "MuseTalk": "audio + video", "LatentSync": "audio + video",
         "Wav2Lip": "audio + video", "Ditto": "audio + still"}
BCITE = {"Wav2Lip": "wav2lip", "MuseTalk": "musetalk", "LatentSync": "latentsync", "Ditto": "ditto"}
bfiles = {c: f"baselines/baselines_{c}.json" for c in CH4}
LSE = load("baselines/lse.json")
if all(os.path.exists(os.path.join(D, bfiles[c])) for c in CH4):
    def b_metrics(lab, c):
        """Mean of one method on the clips of one character, or None if the method has no output for it."""
        if lab == "Teacher":
            m = {"sync": float(np.mean([x["sync_teacher"] for x in load(bfiles[c])["Ours"]["clips"].values()]))}
            ids = list(load(bfiles[c])["Ours"]["clips"])
        else:
            m0 = get(bfiles[c], lab, c)
            if not m0:
                return None
            m = dict(m0)
            cl = load(bfiles[c])[lab]["clips"]
            ids = list(cl)
            tm = load(f"baselines/timing_{lab}.json")
            if lab != "Ours" and tm:
                m["rtf"] = sum(tm[i] for i in ids if i in tm) / sum(cl[i]["frames"] / 20 for i in ids if i in tm)
        ls = [LSE.get(lab, {}).get(i, {}) for i in ids]
        ok = [x for x in ls if "lse_c" in x]
        if ok and len(ok) == len(ids):
            m["lse_c"] = float(np.mean([x["lse_c"] for x in ok]))
            m["lse_d"] = float(np.mean([x["lse_d"] for x in ok]))
        return m

    cols_b = [("sharp_face", "Sharp$_f$", 2, 1), ("sharp_mouth", "Sharp$_m$", 2, 1), ("fid", "FID", 1, -1),
              ("fd_dino", "FD$_\\text{DINO}$", 2, -1), ("sync", "Sync", 3, 0), ("lse_c", "LSE-C", 2, 0),
              ("lse_d", "LSE-D", 2, 0), ("mouth_dyn", "Dyn", 2, 0), ("rtf", "RTF", 3, -1)]
    METHODS = ["Teacher", "Ours", "Wav2Lip", "MuseTalk", "LatentSync", "Ditto"]

    def b_rows(chars):
        rows = []
        for lab in METHODS:
            ms = [b_metrics(lab, c) for c in chars]
            if not all(ms):
                continue
            m = {k: float(np.mean([x[k] for x in ms])) for k, _, _, _ in cols_b if all(x.get(k) is not None and np.isfinite(x[k]) for x in ms)}
            nm = {"Ours": "Ours (full recipe)", "Teacher": "Teacher (InfiniteTalk)"}.get(lab) or f"{lab}~\\cite{{{BCITE[lab]}}}"
            rows.append((f"{nm} & {BKIND[lab]}", m, "AE" if lab == "Teacher" else ""))
        return rows

    hd = "Method & Input & " + head(cols_b)
    three = ["covek", "zena", "cgi"]
    write("baselines.tex", r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Comparison with open-source methods on two held-out clips per character (one Serbian, one English), mean over
the Man, the Woman and CGI; on Anime only Wav2Lip runs, and only with a manually given face box (\cref{tab:baselines_char}).
RTF: generation time on one H200 divided by clip duration, excluding model loading and including each method's face
preprocessing. Dubbing methods (input: audio + video) receive a teacher video of the same character and repaint only its
mouth region, so everything outside the mouth is copied teacher footage, which favours them on Sharp$_f$, FID and
FD$_\text{DINO}$. Frame-by-frame measures against the teacher are omitted, since only our output follows the teacher's
head track. Sync uses our SyncNet, which also supervises our mouth expert and therefore favours our model; LSE-C/D use
the public SyncNet~\cite{syncnet}, against which lip-sync methods such as Wav2Lip are trained. Best in bold where
comparable.}\label{tab:baselines}
\resizebox{\textwidth}{!}{\begin{tabular}{ll""" + "c" * len(cols_b) + r"""}\toprule
""" + hd + r"""\\\midrule
""" + table(cols_b, [(None, b_rows(three))]) + r"""
\bottomrule\end{tabular}}\end{table*}""")
    write("baselines_char.tex", r"""\begin{table*}[tp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Comparison with open-source methods per character (two held-out clips each); columns as in
\cref{tab:baselines}. On Anime, MuseTalk, LatentSync and Ditto find no face, and Wav2Lip needs a manually given face
box; LSE-C/D are not available there because the public pipeline's face tracker finds no face.}\label{tab:baselines_char}
\resizebox{\textwidth}{!}{\begin{tabular}{ll""" + "c" * len(cols_b) + r"""}\toprule
""" + hd + r"""\\\midrule
""" + table(cols_b, [(NAME[c], b_rows([c])) for c in CH4]).replace(
        f"\\multicolumn{{{len(cols_b) + 1}}}", f"\\multicolumn{{{len(cols_b) + 2}}}") + r"""
\bottomrule\end{tabular}}\end{table*}""")
    print("baseline tables written")
else:
    print("baseline tables skipped: no data/baselines/baselines_<char>.json yet")
