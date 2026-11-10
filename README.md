# avatar-distill

Distil an audio-driven talking-head video model (e.g. InfiniteTalk) into a small real-time avatar, one character at a
time, with the same recipe for every character (photoreal, CGI, anime). Paper: `paper/main.tex`.

```
teacher renders ─► 20 fps frames, train/val split, automatic eye/mouth/head boxes
                 ─► keyframe autoencoder │ Whisper-tiny features │ SyncNet           (shared by all characters)
                 ─► head stabilisation (ECC track, Lanczos warps) ─► latents          (per character from here)
                 ─► S1: L1 step model ─► M: mouth expert ─► decoder with the still image + DINOv3 discriminators
                 ─► renders, metrics (results/paper/<char>.json), results.md
```

## Data

`AV_SRC` is a folder with the teacher's renders:

```
$AV_SRC/out/<id>.mp4                 416x720 (any fps; re-encoded to 20 fps)
$AV_SRC/data/wav/<id>.wav            the clip's audio, 16 kHz mono
$AV_SRC/data/manifest.jsonl          one line per clip: {"id": ..., "character": ..., "language": ...}
```

A few hours per character are enough (we used ~4 h). Every 25th clip of each character and language is held out.

## Setup

```
pip install -r requirements.txt          # Python >= 3.10, CUDA PyTorch, ffmpeg on PATH
scripts/fetch_weights.sh                 # Whisper-tiny, DINOv3 ViT-S/B (timm), VGG/AlexNet (LPIPS), Inception (FID)
```

## Train everything

On one machine (all visible GPUs; stages resume and finished stages are skipped):

```
AV_SRC=/path/to/teacher scripts/pipeline.sh all
```

On a Slurm cluster (one job per stage, per-character chains in parallel; `CONTAINER=` for pyxis/enroot):

```
AV_SRC=/path/to/teacher [CHARS=man,anime] [CONTAINER=img.sqsh MOUNTS=/data:/data] scripts/slurm_submit.sh
```

One stage by hand: `scripts/pipeline.sh <prep|ae|audio|syncnet|stab|latents>` or
`scripts/pipeline.sh <s1|mouth|rec|eval> <character>`. `SMOKE=1` runs every stage for a few minutes (test).

Budgets (one H200): autoencoder 6 h, SyncNet 3 h; per character L1 6 h, mouth expert 12 GPU-h, decoder 4 h
(`H_AE`, `H_SYNC`, `H_S1`, `M_GPU_HOURS`, `H_REC`). Results: `work/char_<c>/results/` (side-by-side renders,
`paper/<c>.json`) and `work/results.md`.

## Use a trained avatar

```
cd avatar
AV_ROOT=../work/char_<c> AV_CHARS=<c> python render.py \
  --step "../work/char_<c>/models/step.pt+../work/char_<c>/models/step3_M_last.pt|../work/char_<c>/models/dec_REC.pt" \
  --wav speech_16k.wav --char <c> --out out.mp4 --track-from <any clip id of the character>
```

`export_onnx.py` exports the step model, the mouth expert, the decoder and the audio encoder for a TensorRT runtime.

## Layout

| file | what |
|---|---|
| `avatar/prep.py` | re-encode, split, motion maps |
| `avatar/regions.py` | automatic eye / mouth / head boxes |
| `avatar/ae.py`, `latents.py` | keyframe autoencoder, latents |
| `avatar/audio.py` | Whisper-tiny features (2 s window, 0.6 s look-ahead) |
| `avatar/syncnet.py` | lip-sync expert trained on the teacher data |
| `avatar/stab.py` | head stabilisation (ECC track, aligned videos, retrack) |
| `avatar/step.py` | L1 step model (U-Net over the latent grid), free-running training |
| `avatar/step3.py` | mouth expert (SyncNet + LPIPS + GAN through the decoder) |
| `avatar/dec_ft.py`, `ddisc.py` | reference decoder, DINOv3 projected discriminators, temporal loss |
| `avatar/render.py` | inference (hybrid: L1 history, expert mouth), side-by-side renders |
| `avatar/eval_paper.py` | all metrics of the paper |
| `scripts/` | pipeline, Slurm chain, weights, result tables |
