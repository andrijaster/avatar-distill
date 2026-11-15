# Sourced by the scripts: reads the settings file and derives the variables the Python code looks at.
#   -c <file> as the first argument, or CONFIG=<file>; default configs/default.conf.
# A file holds KEY=VALUE lines (# comments). A variable already set in the environment wins over the file, so
# `H_REC=1 scripts/pipeline.sh rec man` still works for a one-off change.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
load_config() {
  local f=$1 line k v
  [ -f "$f" ] || { echo "settings file $f not found" >&2; exit 1; }
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}; [[ "$line" == *=* ]] || continue
    k=$(echo "${line%%=*}" | tr -d '[:space:]'); v=${line#*=}
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { echo "$f: bad line: $line" >&2; exit 1; }
    [ -n "${!k+x}" ] || export "$k=$(eval "echo $v")"
  done < "$f"
}
if [ "${1:-}" = "-c" ]; then CONFIG=${2:?-c needs a file}; shift 2; fi
export CONFIG=$(realpath -m "${CONFIG:-$HERE/configs/default.conf}")
load_config "$CONFIG"
FPS25=${FPS25:-1}; BACKBONE=${BACKBONE:-unet}
case $BACKBONE in
  unet) export AV_SIZE=${AV_SIZE:-small} ;;
  dit)  export AV_SIZE=${AV_SIZE:-dit} ;;
  *) echo "BACKBONE must be unet or dit (got $BACKBONE)" >&2; exit 1 ;;
esac
case $FPS25 in 0|1) ;; *) echo "FPS25 must be 0 or 1 (got $FPS25)" >&2; exit 1 ;; esac
export FPS25 BACKBONE
# the root the final model of a character lives in, and the environment its code needs
# (25 fps: 5 frames per latent, window encoder, the mouth expert also draws the eyes)
final_root() { if [ "$FPS25" = 1 ]; then echo "$1/w5_$2"; else echo "$1/char_$2"; fi; }
final_env() { if [ "$FPS25" = 1 ]; then echo "AV_NPH=5 AV_ENC_WIN=5 AV_HYB_EYES=1"; fi; }
