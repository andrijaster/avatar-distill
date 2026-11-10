#!/bin/bash
# Pretrained weights and the two extra packages, into AV_CACHE (default ./work/cache) and avatar/whisper-tiny.
#   Whisper-tiny encoder (audio features), DINOv3 ViT-S/16 + ViT-B/16 (timm, discriminators, FD-DINO),
#   VGG16 / AlexNet (LPIPS), Inception (FID, pytorch-fid).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
C=$(realpath -m ${AV_CACHE:-$HERE/work/cache}); T=${TORCH_HOME:-$C/torch}/hub/checkpoints
mkdir -p $C/dinov3/small $C/dinov3/base $T $HERE/avatar/whisper-tiny
HF=https://huggingface.co
get() { [ -s "$2" ] || curl -fsSL -o "$2" "$1"; }
get $HF/openai/whisper-tiny/resolve/main/model.safetensors $HERE/avatar/whisper-tiny/model.safetensors
get $HF/openai/whisper-tiny/resolve/main/preprocessor_config.json $HERE/avatar/whisper-tiny/preprocessor_config.json
for s in small base; do
  get $HF/timm/vit_${s}_patch16_dinov3.lvd1689m/resolve/main/model.safetensors $C/dinov3/$s/model.safetensors
done
get https://download.pytorch.org/models/vgg16-397923af.pth $T/vgg16-397923af.pth
get https://download.pytorch.org/models/alexnet-owt-7be5be79.pth $T/alexnet-owt-7be5be79.pth
get https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth \
    $T/pt_inception-2015-12-05-6726825d.pth
echo "weights in $C and $HERE/avatar/whisper-tiny"
