#!/bin/bash
# The whole recipe, from teacher videos to a real-time avatar per character, one stage at a time or all at once.
#
#   scripts/pipeline.sh all                 # every stage in order on this machine (resumes; finished stages skipped)
#   scripts/pipeline.sh <stage> [char]      # one stage (scripts/slurm_submit.sh submits them as a Slurm chain)
#
# Stages (shared):   prep -> ae -> audio -> syncnet -> stab -> latents
# Stages (per char): s1 -> mouth -> rec -> eval
#   prep     re-encode the teacher videos to 20 fps, train/val split, motion maps   (base root)
#   ae       keyframe autoencoder (H_AE h; AE_GAN=1 adds the GAN phase, H_GAN h)
#   audio    Whisper-tiny features per latent
#   syncnet  lip-sync expert on the teacher data (H_SYNC h)
#   stab     head stabilisation: ECC track of every clip to the character's still image, aligned videos (stab root)
#   latents  AE latents of the aligned keyframes + statistics, then one root per character
#   s1       L1 step model on the aligned latents (H_S1 h, 1 GPU)
#   mouth    mouth expert (step3: SyncNet + LPIPS + GAN on the mouth), NGPU GPUs, M_GPU_HOURS / NGPU h
#   rec      decoder with the character's still image + DINOv3 discriminators + temporal loss (H_REC h)
#   eval     all metrics on every validation clip (results/paper/<char>.json) + side-by-side renders
#
# Environment: AV_SRC (teacher data, see README), AV_WORK (default ./work), CHARS (comma list, default: all in the
# manifest), REGIONS (hand-made regions.json; default: found automatically, regions.py), NGPU (default: all visible GPUs), SMOKE=1 for a
# minutes-long run of every stage, PY (python), AV_CACHE (weights from scripts/fetch_weights.sh, default $AV_WORK/cache).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
CODE=$HERE/avatar
WORK=$(realpath -m ${AV_WORK:-$HERE/work})
export AV_SRC=$(realpath -m ${AV_SRC:?set AV_SRC to the teacher data folder})
export AV_CACHE=${AV_CACHE:-$WORK/cache}
export TORCH_HOME=${TORCH_HOME:-$AV_CACHE/torch} HF_HUB_OFFLINE=1
PY=${PY:-python -u}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}; [ "$NGPU" -ge 1 ] || NGPU=1
BASE=$WORK/base; STAB=$WORK/stab
if [ -z "${CHARS:-}" ]; then
  CHARS=$(python3 -c "import json,sys; print(','.join(sorted({json.loads(l)['character'] for l in open(sys.argv[1])})))" \
          "$AV_SRC/data/manifest.jsonl")
fi
H_AE=${H_AE:-6}; H_GAN=${H_GAN:-4}; H_SYNC=${H_SYNC:-3}; H_S1=${H_S1:-6}; M_GPU_HOURS=${M_GPU_HOURS:-12}; H_REC=${H_REC:-4}
EV=1800; EVS=1200
if [ "${SMOKE:-0}" = 1 ]; then H_AE=0.03; H_GAN=0.03; H_SYNC=0.03; H_S1=0.03; M_GPU_HOURS=0.03; H_REC=0.03; EV=60; EVS=60; fi
H_M=$(python3 -c "print(round($M_GPU_HOURS / $NGPU, 3))")
MARGS="--sync 0.1 --local-res half --gan-head 0 --noise-dim 64 --lr 4e-5 --mouth-px 6 --lpips-mouth 1"
cd $CODE

say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
# run <root> <stage-name> <command...>: done marker, three tries (the trainers resume from *_last.pt), log per stage
run() {
  local root=$1 name=$2; shift 2
  mkdir -p $root/done $root/logs
  if [ -f $root/done/$name ]; then say "skip $name ($root)"; return 0; fi
  local t
  for t in 1 2 3; do
    say "START $name ($root, try $t)"
    if "$@" >> $root/logs/run_$name.out 2>&1; then touch $root/done/$name; say "DONE $name"; return 0; fi
    say "ERROR in $name, see $root/logs/run_$name.out"; tail -5 $root/logs/run_$name.out; sleep 20
  done
  return 1
}
in_base() { env AV_ROOT=$BASE AV_CHARS=$CHARS "$@"; }
in_stab() { env AV_ROOT=$STAB AV_CHARS=$CHARS STAB_SRC=$BASE "$@"; }
in_char() { local c=$1; shift; env AV_ROOT=$WORK/char_$c AV_CHARS=$c STAB_SRC=$BASE "$@"; }

stage_prep() {
  mkdir -p $BASE
  run $BASE prep in_base $PY prep.py frames --workers $(nproc)
  if [ -n "${REGIONS:-}" ]; then cp $REGIONS $BASE/regions.json
  else run $BASE regions in_base $PY regions.py auto --out $BASE/regions.json; fi      # eyes / mouth / head boxes
  run $BASE maps in_base $PY prep.py maps
}
stage_ae() {
  run $BASE ae_base in_base $PY ae.py base --hours $H_AE --eval-every $EV
  if [ "${AE_GAN:-0}" = 1 ]; then run $BASE ae_gan in_base $PY ae.py gan --hours $H_GAN --eval-every $EV
  else [ -f $BASE/models/ae_gan.pt ] || cp $BASE/models/ae_base.pt $BASE/models/ae_gan.pt; fi
}
stage_audio() { run $BASE audio in_base $PY audio.py extract; }
stage_syncnet() { run $BASE syncnet in_base bash -c "$PY syncnet.py train --hours $H_SYNC && $PY syncnet.py check"; }
stage_stab() {
  mkdir -p $STAB/data $STAB/models; cp $BASE/regions.json $STAB/regions.json
  ln -sfn $BASE/data/feat $STAB/data/feat
  for m in ae_base.pt ae_gan.pt syncnet.pt; do ln -sf $BASE/models/$m $STAB/models/$m; done
  run $STAB stab in_stab bash -c "$PY stab.py track --workers $(nproc) && $PY stab.py check"
}
stage_latents() {
  run $STAB latents in_stab bash -c "$PY latents.py && $PY latents.py --stats-only"
  local c all=$CHARS
  for c in ${CHARS//,/ }; do
    local R=$WORK/char_$c
    mkdir -p $R/data $R/models $R/logs $R/results
    for d in frames lat feat track; do ln -sfn $(realpath $STAB/data/$d) $R/data/$d; done
    cp $STAB/data/ref_$c.png $R/data/; cp $STAB/regions.json $R/regions.json
    for m in ae_gan.pt syncnet.pt; do ln -sf $(realpath $STAB/models/$m) $R/models/$m; done
    python3 - "$STAB" "$R" "$c" "$all" <<'PY'
import json, sys
import numpy as np
stab, r, ch, allc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
idx = [v for v in json.load(open(stab + "/data/index.json")) if v["character"] == ch]
json.dump(idx, open(r + "/data/index.json", "w"), indent=0)
st = dict(np.load(stab + "/data/lat_stats.npz"))
st["canon"] = st["canon"][[allc.index(ch)]]
np.savez(r + "/data/lat_stats.npz", **st)
PY
  done
}
stage_s1() { local c=$1 R=$WORK/char_$1
  run $R s1 in_char $c $PY step.py --hours $H_S1 --eval-every $EVS; }
stage_mouth() { local c=$1 R=$WORK/char_$1
  run $R mouth in_char $c torchrun --standalone --nproc_per_node=$NGPU step3.py --tag M --hours $H_M --workers 8 \
      --eval-every $EV $MARGS; }
stage_rec() { local c=$1 R=$WORK/char_$1
  run $R rec in_char $c $PY dec_ft.py --tag REC --hours $H_REC --step $R/models/step.pt --ae $R/models/ae_gan.pt \
      --mouth $R/models/step3_M_last.pt --ref --lpips 1 --lpips-mouth 1 --mouth-w 4 --gan-crop head \
      --gan-dino base --gan-face 0.3 --gan-dino-mouth 0.15 --temporal 2; }
stage_eval() { local c=$1 R=$WORK/char_$1; local M="models/step.pt+models/step3_M_last.pt"
  run $R render in_char $c $PY render.py --step "$R/models/step.pt+$R/models/step3_M_last.pt|$R/models/dec_REC.pt" \
      --limit 4 --tag REC --retrack
  run $R eval in_char $c $PY eval_paper.py --name $c --retrack --ae-ceiling models/ae_gan.pt \
      --spec "S1=models/step.pt" "S1M=$M" "REC=$M|models/dec_REC.pt"; }

# per-character stages over all characters: one GPU per character for s1 / rec / eval (in parallel), all GPUs for mouth
each_parallel() {
  local st=$1 c i=0 pids=()
  for c in ${CHARS//,/ }; do
    ( export CUDA_VISIBLE_DEVICES=$((i % NGPU)); stage_$st $c ) & pids+=($!); i=$((i + 1))
    if [ $((i % NGPU)) = 0 ]; then wait "${pids[@]}"; pids=(); fi
  done
  [ ${#pids[@]} = 0 ] || wait "${pids[@]}"
}

case "${1:-all}" in
  all)
    say "chars $CHARS, $NGPU GPU, work $WORK"
    stage_prep; stage_ae; stage_audio; stage_syncnet; stage_stab; stage_latents
    each_parallel s1
    for c in ${CHARS//,/ }; do stage_mouth $c; done
    each_parallel rec
    each_parallel eval
    python3 $HERE/scripts/tables.py $WORK > $WORK/results.md && say "results: $WORK/results.md" ;;
  prep|ae|audio|syncnet|stab|latents) stage_$1 ;;
  s1|mouth|rec|eval) stage_$1 ${2:?character} ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
