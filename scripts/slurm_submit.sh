#!/bin/bash
# Submit the whole recipe as a chain of Slurm jobs (each job = one stage of scripts/pipeline.sh, afterok dependencies).
#   [CONTAINER=image.sqsh MOUNTS=a:a,b:b] [PARTITION=..] scripts/slurm_submit.sh [-c settings.conf]
# Per-character chains run in parallel; the mouth expert gets NGPU_M GPUs. Same environment knobs as pipeline.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${AV_SRC:?set AV_SRC (in the settings file or the environment)}"
export AV_SRC=$(realpath -m $AV_SRC)
WORK=$(realpath -m ${AV_WORK:-$HERE/work}); mkdir -p $WORK/slurm
NGPU_M=${NGPU_M:-3}
if [ -z "${CHARS:-}" ]; then
  CHARS=$(python3 -c "import json,sys; print(','.join(sorted({json.loads(l)['character'] for l in open(sys.argv[1])})))" \
          "$AV_SRC/data/manifest.jsonl")
fi
PART=${PARTITION:+--partition=$PARTITION}
# job <name> <gpus> <cpus> <hours> <dependency or ""> <pipeline args...>
job() {
  local name=$1 g=$2 c=$3 h=$4 dep=$5; shift 5
  local pre=""
  [ -n "${CONTAINER:-}" ] && pre="srun --container-image=$CONTAINER ${MOUNTS:+--container-mounts=$MOUNTS} --container-workdir=$HERE"
  local gres=""; [ "$g" -gt 0 ] && gres="--gres=gpu:$g"
  sbatch --parsable $PART $gres --cpus-per-task=$c --mem=$((c * 6))G --time=$((${h%.*} + 2)):00:00 \
    --job-name=avd-$name ${dep:+--dependency=afterok:$dep} --output=$WORK/slurm/%x-%j.out \
    --export=ALL,AV_SRC=$AV_SRC,AV_WORK=$WORK,CONFIG=$CONFIG,CHARS=${CHARS//,/:},NGPU=$g \
    --wrap="export CHARS=\${CHARS//:/,}; $pre bash $HERE/scripts/pipeline.sh $*"
}
jp=$(job prep 0 32 4 "" prep)
ja=$(job ae 1 16 ${H_AE:-6} $jp ae)
ju=$(job audio 1 8 2 $jp audio)
js=$(job syncnet 1 16 ${H_SYNC:-3} $ju syncnet)
jt=$(job stab 0 32 6 $ja stab)
jl=$(job latents 1 16 3 $jt:$js latents)
echo "prep $jp | ae $ja | audio $ju | syncnet $js | stab $jt | latents $jl"
for c in ${CHARS//,/ }; do
  j1=$(job s1-$c 1 16 ${H_S1:-6} $jl s1 $c)
  jw=$(job w5-$c 1 16 ${H_AE5:-4} $j1 w5 $c)                      # no-ops with FPS25=0
  js1=$(job s1w-$c 1 16 ${H_S1W:-3} $jw s1w $c)
  j2=$(job mouth-$c $NGPU_M $((NGPU_M * 16)) 5 $js1 mouth $c)
  j3=$(job rec-$c 1 16 ${H_REC:-4} $j2 rec $c)
  j4=$(job eval-$c 1 16 4 $j3 eval $c)
  echo "$c: s1 $j1 | w5 $jw | s1w $js1 | mouth $j2 | rec $j3 | eval $j4"
done
