# avatar-distill

Distil an audio-driven talking-head video model (e.g. InfiniteTalk) into a small real-time avatar, one character at a
time, with the same recipe for every character (photoreal, CGI, anime). Paper: `paper/main.tex`.

```
teacher renders ─► frames, train/val split, automatic eye/mouth/head boxes
                 ─► keyframe autoencoder │ Whisper-tiny features │ SyncNet           (shared by all characters)
                 ─► head stabilisation (ECC track, Lanczos warps) ─► latents          (per character from here)
                 ─► S1: L1 step model
                 ─► native 25 fps: window autoencoder (encoder sees 5 frames, decoder draws 5 frames per latent)
                 ─► S1 on the window latents ─► M: mouth expert ─► decoder with the still image + DINOv3 discriminators
                 ─► renders, metrics (results/paper/<char>.json), results.md
```

The model runs at 5 latents per second. Each latent is encoded from a window of five teacher frames and the decoder
renders the five frames between two latents, so the output has the teacher's own 25 fps and its motion is as even
as the teacher's. (An earlier variant re-encoded the teacher to 20 fps and encoded keyframes only; `FPS25=0`
reproduces it. Dropping every fifth frame leaves one double step in every four frames, which shows as stutter.)

## Results

Four characters (two photorealistic, one CGI, one anime), ~4 h of InfiniteTalk renders each, all validation clips,
free-running from audio. Values relative to the teacher unless noted; full tables in the paper.

| full recipe, 25 fps | Man | Woman | CGI | Anime | mean |
|---|---|---|---|---|---|
| Sync (teacher) | 0.788 (0.746) | 0.796 (0.764) | 0.774 (0.704) | 0.564 (0.446) | 0.731 |
| Lip-r | 0.81 | 0.80 | 0.74 | 0.40 | 0.69 |
| mouth motion (Dyn) | 0.80 | 0.80 | 0.85 | 0.92 | 0.84 |
| face detail (Sharp_f) | 0.99 | 0.92 | 0.83 | 0.72 | 0.87 |
| mouth detail (Sharp_m) | 0.96 | 0.85 | 0.86 | 0.84 | 0.88 |
| FID | 9.5 | 10.3 | 6.9 | 4.0 | 7.6 |
| FD-DINO | 0.60 | 0.35 | 0.48 | 0.18 | 0.40 |

Speed: about 13x real time in PyTorch on one H200 (RTF 0.074), 18 M parameters in total.

## Samples

Held-out clips, left: InfiniteTalk teacher, right: ours. The previews below are silent loops; the table links the
15-second clips with sound in `samples/`.

| Man | Woman | CGI | Anime |
|---|---|---|---|
| ![Man](samples/preview/ours_covek.webp) | ![Woman](samples/preview/ours_zena.webp) | ![CGI](samples/preview/ours_cgi.webp) | ![Anime](samples/preview/ours_anime.webp) |

Keyframe encoder at 20 fps against the window encoder at 25 fps:

![20 fps against 25 fps](samples/preview/man_20fps_vs_25fps.webp)

Teacher, ours, Wav2Lip, MuseTalk, LatentSync, Ditto:

![methods](samples/preview/methods_covek.webp)

Clips with sound:

| | English | Serbian |
|---|---|---|
| Man | [ours_covek_en.mp4](samples/ours_covek_en.mp4) | [ours_covek_sr.mp4](samples/ours_covek_sr.mp4) |
| Woman | [ours_zena_en.mp4](samples/ours_zena_en.mp4) | [ours_zena_sr.mp4](samples/ours_zena_sr.mp4) |
| CGI | [ours_cgi_en.mp4](samples/ours_cgi_en.mp4) | [ours_cgi_sr.mp4](samples/ours_cgi_sr.mp4) |
| Anime | [ours_anime_en.mp4](samples/ours_anime_en.mp4) | [ours_anime_sr.mp4](samples/ours_anime_sr.mp4) |

- Keyframe encoder at 20 fps against the window encoder at 25 fps, same clip:
  [man_20fps_vs_25fps.mp4](samples/man_20fps_vs_25fps.mp4)
- Teacher, ours, Wav2Lip, MuseTalk, LatentSync and Ditto on the same clip:
  [methods_covek.mp4](samples/methods_covek.mp4), [methods_zena.mp4](samples/methods_zena.mp4),
  [methods_cgi.mp4](samples/methods_cgi.mp4); on the anime character only Wav2Lip runs, with a manually given face
  box: [methods_anime.mp4](samples/methods_anime.mp4). The dubbing methods (Wav2Lip, MuseTalk, LatentSync) repaint
  the mouth of a teacher video; ours and Ditto generate from audio and one still image.

## Data

`AV_SRC` is a folder with the teacher's renders:

```
$AV_SRC/out/<id>.mp4                 416x720, 25 fps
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

All settings live in one file, [`configs/default.conf`](configs/default.conf): where the data is, which variant to
train, how long each stage runs. Copy it, edit it, and pass it with `-c`:

```
cp configs/default.conf configs/mine.conf        # set AV_SRC=/path/to/teacher, CHARS, hours ...
scripts/pipeline.sh -c configs/mine.conf all     # one machine, all visible GPUs
```

Stages resume and finished stages are skipped, so the same command continues an interrupted run. Any setting can
also be given for one run in the environment, which wins over the file:

```
AV_SRC=/path/to/teacher scripts/pipeline.sh all                      # defaults for everything else
AV_SRC=/path/to/teacher SMOKE=1 scripts/pipeline.sh all              # every stage for a few minutes (test)
```

| setting | values | meaning |
|---|---|---|
| `AV_SRC`, `AV_WORK` | paths | teacher renders (required); everything the recipe writes (default `./work`) |
| `CHARS` | `man,anime` | characters to train (default: all in the manifest) |
| `FPS25` | `1` / `0` | window encoder at the teacher's 25 fps (default) / the earlier 20 fps keyframe variant |
| `BACKBONE` | `unet` / `dit` | step model: U-Net (default) or a transformer of the same size ([`configs/dit.conf`](configs/dit.conf)) |
| `H_AE`, `H_SYNC`, `H_S1`, `H_AE5`, `H_S1W`, `M_GPU_HOURS`, `H_REC` | hours | training time per stage |
| `NGPU`, `SMOKE`, `REGIONS`, `AV_CACHE` | | machine, test run, hand-made regions, weights folder |

On a Slurm cluster (one job per stage, per-character chains in parallel; `CONTAINER=` for pyxis/enroot):

```
[CONTAINER=img.sqsh MOUNTS=/data:/data] scripts/slurm_submit.sh -c configs/mine.conf
```

One stage by hand: `scripts/pipeline.sh [-c file] <prep|ae|audio|syncnet|stab|latents>` or
`scripts/pipeline.sh [-c file] <s1|w5|s1w|mouth|rec|eval> <character>`.

Default budgets (one H200): autoencoder 6 h, SyncNet 3 h; per character L1 6 h, window autoencoder 2.5 h, L1 on the
window latents 3 h, mouth expert 12 GPU-h, decoder 3 h.
Results: `work/w5_<c>/results/` (side-by-side renders, `paper/<c>.json`) and `work/results.md`; `work/char_<c>/`
holds the 20 fps keyframe stage the window stage starts from.

## Use a trained avatar

```
scripts/talk.sh [-c configs/mine.conf] <character> speech_16k.wav out.mp4
```

The wav must be 16 kHz mono. The head motion of one of the character's clips is looped under the generated video
(a clip id as the fourth argument picks which). `avatar/export_onnx.py` exports the step model, the mouth expert,
the decoder and the audio encoder for a TensorRT runtime.

## Pretrained avatars

The four characters of the paper, trained with the full recipe at 25 fps, are published as files of the release
[`weights-v1`](https://github.com/andrijaster/avatar-distill/releases/tag/weights-v1), about 50 MB each:

| character | file | name for `talk.sh` |
|---|---|---|
| Man | `avatar_covek.tar.gz` | `covek` |
| Woman | `avatar_zena.tar.gz` | `zena` |
| CGI | `avatar_cgi.tar.gz` | `cgi` |
| Anime | `avatar_anime.tar.gz` | `anime` |

Each archive unpacks into `work/w5_<name>/` and holds what inference needs: the step model, the mouth expert, the
reference decoder (with the character's still image), the latent statistics, the region boxes and one head track.

```
scripts/fetch_weights.sh                                             # Whisper-tiny for the audio features
gh release download weights-v1 -R andrijaster/avatar-distill -p 'avatar_covek.tar.gz'
tar xzf avatar_covek.tar.gz                                          # -> work/w5_covek/
scripts/talk.sh covek speech_16k.wav out.mp4
```

The weights have their own licence: they are free for non-commercial use (CC BY-NC 4.0), and any commercial use
needs the prior written consent of Factory Group (andrija.petrovic@factoryww.com). See
[`LICENSE-WEIGHTS.md`](LICENSE-WEIGHTS.md).

## Layout

| file | what |
|---|---|
| `configs/default.conf` | every setting of the recipe; `dit.conf`, `keyframe20.conf` are variants |
| `scripts/pipeline.sh`, `slurm_submit.sh`, `talk.sh` | train (one machine / Slurm), speak a wav with a trained avatar |
| `avatar/prep.py` | re-encode, split, motion maps |
| `avatar/regions.py` | automatic eye / mouth / head boxes |
| `avatar/ae.py`, `latents.py` | autoencoder (keyframe or 5-frame window encoder; 4 or 5 frames per latent), latents |
| `avatar/fps25.py` | head-aligned frames and head track at the teacher's 25 fps |
| `avatar/recon.py` | check of an autoencoder: decoder on the true latents next to the teacher, evenness of motion |
| `avatar/audio.py` | Whisper-tiny features (2 s window, 0.6 s look-ahead) |
| `avatar/syncnet.py` | lip-sync expert trained on the teacher data |
| `avatar/stab.py` | head stabilisation (ECC track, aligned videos, retrack) |
| `avatar/step.py` | L1 step model (U-Net over the latent grid; `AV_SIZE=dit` trains a transformer of the same size instead), free-running training |
| `avatar/step3.py` | mouth expert (SyncNet + LPIPS + GAN through the decoder) |
| `avatar/dec_ft.py`, `ddisc.py` | reference decoder, DINOv3 projected discriminators, temporal loss |
| `avatar/render.py` | inference (hybrid: L1 history, expert mouth), side-by-side renders |
| `avatar/eval_paper.py` | all metrics of the paper |
| `scripts/` | pipeline, Slurm chain, weights, result tables |

## Licence

Everything here is for non-commercial use only.

- Code: [PolyForm Noncommercial License 1.0.0](LICENSE) (research, teaching, evaluation, personal use).
- Trained avatars (release files and anything derived from them): [`LICENSE-WEIGHTS.md`](LICENSE-WEIGHTS.md),
  CC BY-NC 4.0.

Any commercial use of the code or of the avatars needs the prior written consent of Factory Group. For a commercial
licence, contact Andrija Petrović, andrija.petrovic@factoryww.com.
