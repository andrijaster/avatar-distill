"""Export to ONNX (for TensorRT), as own/export_onnx.py: Whisper features, step, decoder; checked against PyTorch.

    python export_onnx.py --step models/step3_A.pt --ae models/ae_gan.pt --out onnx/A
-> feat.onnx  pcm [1,32000] -> [1,40,384]      (STFT as convolutions, TensorRT can run it)
   step.onnx  hist [1,8,16,90,52], feat [1,40,384], char [1] i64, noise [1,64] -> [1,16,90,52] (normalised)
   dec.onnx   za, zb [4,16,90,52], phase [4] i64 -> [4,720,416,3] u8
   stats.npz, meta.npz
"""
import argparse
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DATA, HIST, LC, LH, LW, ROOT
from audio import HOP, NFFT, WIN, WhisperFeat
from nets import Decoder, make_step


class FeatConv(nn.Module):
    def __init__(self, wf):
        super().__init__()
        self.wf = wf
        n = torch.arange(NFFT, dtype=torch.float64)
        k = torch.arange(NFFT // 2 + 1, dtype=torch.float64)[:, None]
        win = torch.hann_window(NFFT, dtype=torch.float64)
        ang = 2 * torch.pi * k * n / NFFT
        self.register_buffer("cos", (torch.cos(ang) * win).float()[:, None])
        self.register_buffer("sin", (-torch.sin(ang) * win).float()[:, None])

    def forward(self, pcm):
        x = F.pad(pcm[:, None], (NFFT // 2, NFFT // 2), mode="reflect")
        re, im = F.conv1d(x, self.cos, stride=HOP), F.conv1d(x, self.sin, stride=HOP)
        spec = (re * re + im * im)[..., :-1]
        m = torch.clamp(self.wf.mel @ spec, min=1e-10).log10()
        m = torch.maximum(m, m.amax((1, 2), keepdim=True) - 8.0)
        mel = (m + 4.0) / 4.0
        wf = self.wf
        x = F.gelu(wf.conv1(mel))
        x = F.gelu(wf.conv2(x)).transpose(1, 2)
        x = x + wf.pos[: x.shape[1]]
        B, T, d = x.shape
        for L in wf.layers:
            h = L["ln1"](x)
            q = (L["q"](h) * (d // wf.heads) ** -0.5).view(B, T, wf.heads, -1).transpose(1, 2)
            k = L["k"](h).view(B, T, wf.heads, -1).transpose(1, 2)
            v = L["v"](h).view(B, T, wf.heads, -1).transpose(1, 2)
            a = torch.softmax(q @ k.transpose(-1, -2), -1) @ v
            x = x + L["o"](a.transpose(1, 2).reshape(B, T, d))
            x = x + L["fc2"](F.gelu(L["fc1"](L["ln2"](x))))
        return wf.ln(x)[:, -40:]


class DecU8(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, za, zb, phase):
        return (self.dec(za, zb, phase).clamp(0, 1) * 255 + 0.5).permute(0, 2, 3, 1).to(torch.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.mha.set_fastpath_enabled(False)
    wf = WhisperFeat().eval()
    feat = FeatConv(wf).eval()
    ck = torch.load(a.step, map_location="cpu")
    step = make_step(ck["cfg"], ck.get("noise_dim", 0)).eval()
    step.load_state_dict(ck["model"])
    dk = torch.load(a.ae, map_location="cpu")
    dec = Decoder(dk["cfg"]["dec"]).eval()
    dec.load_state_dict(dk["dec"])
    pcm = torch.randn(1, WIN) * 0.05
    args = dict(feat=(pcm,),
                step=(torch.randn(1, HIST, LC, LH, LW), torch.randn(1, 40, 384), torch.tensor([1]))
                + ((torch.randn(1, step.noise_dim),) if step.noise_dim else ()),
                dec=(torch.randn(4, LC, LH, LW), torch.randn(4, LC, LH, LW), torch.arange(4)))
    names = dict(feat=["pcm"], step=["hist", "feat", "char", "noise"][: len(args["step"])], dec=["za", "zb", "phase"])
    mods = dict(feat=feat, step=step, dec=DecU8(dec))
    with torch.no_grad():
        print(f"log-mel kao konvolucija vs STFT: {(feat(pcm) - wf(pcm)).abs().max():.2e}")
        for k, m in mods.items():
            torch.onnx.export(m, args[k], out / f"{k}.onnx", input_names=names[k], output_names=["out"], opset_version=17)
        ref = {k: m(*args[k]).numpy() for k, m in mods.items()}
    shutil.copy(DATA / "lat_stats.npz", out / "stats.npz")
    np.savez(out / "meta.npz", noise_dim=step.noise_dim, width=LW * 8, height=LH * 8, step=str(a.step), ae=str(a.ae))
    for k in mods:
        s = ort.InferenceSession(str(out / f"{k}.onnx"), providers=["CPUExecutionProvider"])
        r = s.run(None, {n: x.numpy() for n, x in zip(names[k], args[k])})[0]
        d = np.abs(r.astype(np.float32) - ref[k].astype(np.float32)).max()
        print(f"{k}.onnx: {(out / f'{k}.onnx').stat().st_size / 1e6:.1f} MB, najveća razlika prema PyTorch-u {d:.2e}")


if __name__ == "__main__":
    main()
