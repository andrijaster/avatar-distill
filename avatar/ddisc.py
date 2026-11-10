"""Projected discriminator on frozen DINOv3 features (as in ADD / StyleGAN-T / Projected GAN).

A PatchGAN trained from scratch barely tells an L1-blurred face from a real one (its hinge loss stays ~4, i.e.
chance); a frozen self-supervised ViT already separates sharp from blurred texture, so small trainable heads on
its token maps of several depths give the decoder a strong, stable signal. Only the heads are trained; the
gradient to the fake image flows through the frozen backbone. DiffAugment (colour + translation) on both real
and fake keeps the heads from memorising.

    bb = backbone("small"); d = DinoDisc(bb)      # d(x): x [B,3,H,W] in 0..1, H, W multiples of 16 -> logits [B,N]
Weights: timm/vit_{small,base}_patch16_dinov3.lvd1689m in DINO_DIR/<size>/model.safetensors.
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

CACHE = Path(os.environ.get("AV_CACHE", "work/cache")).resolve()
DINO_DIR = CACHE / "dinov3"                         # scripts/fetch_weights.sh
if (CACHE / "pylib").exists() and str(CACHE / "pylib") not in sys.path:   # optional extra packages (timm)
    sys.path.insert(0, str(CACHE / "pylib"))
LAYERS = {"small": (2, 5, 8, 11), "base": (2, 5, 8, 11)}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def backbone(size="small"):
    import timm
    m = timm.create_model(f"vit_{size}_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0,
                          dynamic_img_size=True,
                          pretrained_cfg_overlay=dict(file=str(DINO_DIR / size / "model.safetensors")))
    m.size = size
    return m.eval().requires_grad_(False)


def diffaug(x):
    """Per sample: brightness, saturation, contrast, translation up to 1/8 (reflect), all differentiable."""
    B, dev = x.shape[0], x.device
    r = lambda: torch.rand(B, 1, 1, 1, device=dev, dtype=x.dtype)
    x = x + (r() - 0.5) * 0.2
    m = x.mean(1, keepdim=True)
    x = (x - m) * (r() * 0.5 + 0.75) + m
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * (r() * 0.5 + 0.75) + m
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, :, 2] = (torch.rand(B, 2, device=dev, dtype=x.dtype) - 0.5) * 0.25 * 2   # +-1/8 of the size
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


class Head(nn.Module):
    def __init__(self, c, w=256):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(sn(nn.Conv2d(c, w, 1)), nn.LeakyReLU(0.2),
                                 sn(nn.Conv2d(w, w, 3, 1, 1)), nn.LeakyReLU(0.2),
                                 sn(nn.Conv2d(w, 1, 1)))

    def forward(self, f):
        return self.net(f)


class DinoDisc(nn.Module):
    def __init__(self, bb, w=256, aug=True):
        super().__init__()
        self.bb = [bb]                              # not a submodule: not trained, not saved, not in parameters()
        self.layers = LAYERS[bb.size]
        self.aug = aug
        self.heads = nn.ModuleList(Head(bb.embed_dim, w) for _ in self.layers)

    def forward(self, x):
        if self.aug:
            x = diffaug(x)
        x = (x - MEAN.to(x)) / STD.to(x)
        fs = self.bb[0].forward_intermediates(x, indices=list(self.layers), intermediates_only=True)
        return torch.cat([h(f).flatten(1) for h, f in zip(self.heads, fs)], 1)


if __name__ == "__main__":                         # smoke test: shapes, sharp vs blurred logits, speed
    import time
    dev = "cuda"
    for size in ("small", "base"):
        bb = backbone(size).to(dev)
        d = DinoDisc(bb).to(dev)
        x = torch.rand(24, 3, 304, 352, device=dev, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = d(x)
        o.mean().backward()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = d(x)
            o.mean().backward()
        torch.cuda.synchronize()
        print(size, "logits", tuple(o.shape), "grad", x.grad.abs().mean().item(),
              "train params", sum(p.numel() for p in d.parameters()) / 1e6, "M",
              f"{(time.time() - t) / 10 * 1000:.0f} ms/korak (24 x 304x352)", flush=True)
        xm = torch.rand(24, 3, 160, 304, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            print(size, "usta", tuple(d(xm).shape))
