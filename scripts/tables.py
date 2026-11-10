"""Collect results/paper/*.json of every root under a work folder into Markdown tables (mean over characters too).
    python scripts/tables.py <work folder> [labels ...]"""
import glob
import json
import sys

KEYS = [("sharp_face", "sharp face", 2), ("sharp_mouth", "sharp mouth", 2), ("fid", "FID", 1), ("fd_dino", "FD-DINO", 2),
        ("lpips", "LPIPS", 3), ("psnr", "PSNR", 1), ("ssim", "SSIM", 3), ("sync", "Sync", 3), ("sync_teacher", "Sync (teacher)", 3),
        ("lip_r", "lip r", 2), ("mouth_dyn", "mouth dyn", 2), ("flicker_eyes", "flicker", 2), ("id_cos", "ID cos", 3),
        ("sharp_keep", "keep", 2), ("rtf", "RTF", 3)]
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/**/results/paper/*.json", recursive=True)):
    for lab, r in json.load(open(f)).items():
        if len(sys.argv) > 2 and lab not in sys.argv[2:]:
            continue
        for ch, m in r["chars"].items():
            rows.append((ch, lab, m))
print("| character | model | " + " | ".join(k[1] for k in KEYS) + " |")
print("|" + "---|" * (len(KEYS) + 2))
for ch, lab, m in rows:
    print(f"| {ch} | {lab} | " + " | ".join(f"{m.get(k, float('nan')):.{d}f}" for k, _, d in KEYS) + " |")
