#!/bin/bash
# Speak a wav with a trained avatar.
#   scripts/talk.sh [-c settings.conf] <character> <speech.wav> <out.mp4> [clip id whose head motion to reuse]
# The wav must be 16 kHz mono. Without a clip id the head motion of the character's longest validation clip is looped.
set -euo pipefail
source "$(dirname "$0")/common.sh"
c=${1:?character}; wav=$(realpath "${2:?speech.wav}"); out=$(realpath -m "${3:?out.mp4}"); clip=${4:-}
WORK=$(realpath -m ${AV_WORK:-$HERE/work}); R=$(final_root $WORK $c); M=$R/models
for f in step.pt step3_M_last.pt dec_REC.pt; do [ -f $M/$f ] || { echo "$M/$f missing: train $c first" >&2; exit 1; }; done
[ -n "$clip" ] || clip=$(python3 -c "
import json, sys
v = [v for v in json.load(open(sys.argv[1])) if v['split'] == 'val'] or json.load(open(sys.argv[1]))
print(max(v, key=lambda v: v['seconds'])['id'])" $R/data/index.json)
cd $HERE/avatar
env $(final_env) AV_ROOT=$R AV_CHARS=$c AV_CACHE=${AV_CACHE:-$WORK/cache} ${PY:-python -u} render.py \
  --step "$M/step.pt+$M/step3_M_last.pt|$M/dec_REC.pt" --wav "$wav" --char $c --out "$out" --track-from $clip
