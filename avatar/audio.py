"""Speech features: Whisper-tiny encoder (OpenAI, Apache-2.0) on 2 s windows (from own/audio.py).
Per latent j (keyframe at 0.2 j s) the window ends 0.6 s after it (0.4 s look-ahead past its 200 ms).

    python audio.py extract [--shard 0 --of 1]      # -> data/feat/<id>.npy [n_lat, 40, 384] f16
"""
import argparse
import json

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FEAT, SR, WHISPER, audio_path, logger, videos

HOP, NFFT = 160, 400
WIN_S, LOOKAHEAD_S, KEEP = 2.0, 0.6, 40
WIN = int(WIN_S * SR)
TINY = dict(d_model=384, encoder_attention_heads=6, encoder_layers=4)   # whisper-tiny encoder


class WhisperFeat(nn.Module):
    """Whisper-tiny encoder (log-mel front end included) for short windows: pcm [B, WIN] -> [B, KEEP, 384]."""

    def __init__(self):
        super().__init__()
        from safetensors.torch import load_file
        w = load_file(WHISPER / "model.safetensors")
        pre = json.loads((WHISPER / "preprocessor_config.json").read_text())
        d, self.heads = TINY["d_model"], TINY["encoder_attention_heads"]
        mel = torch.tensor(pre["mel_filters"], dtype=torch.float32)
        self.register_buffer("mel", mel if mel.shape[0] == 80 else mel.T)                       # [80, 201]
        self.register_buffer("window", torch.hann_window(NFFT))
        self.conv1 = nn.Conv1d(80, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.pos = nn.Parameter(w["model.encoder.embed_positions.weight"][: WIN // HOP // 2].clone())
        self.layers = nn.ModuleList()
        for i in range(TINY["encoder_layers"]):
            p = f"model.encoder.layers.{i}."
            L = nn.ModuleDict(dict(ln1=nn.LayerNorm(d), q=nn.Linear(d, d), k=nn.Linear(d, d, bias=False),
                                   v=nn.Linear(d, d), o=nn.Linear(d, d), ln2=nn.LayerNorm(d),
                                   fc1=nn.Linear(d, 4 * d), fc2=nn.Linear(4 * d, d)))
            names = dict(ln1="self_attn_layer_norm", q="self_attn.q_proj", k="self_attn.k_proj",
                         v="self_attn.v_proj", o="self_attn.out_proj", ln2="final_layer_norm", fc1="fc1", fc2="fc2")
            for k, n in names.items():
                L[k].weight.data.copy_(w[p + n + ".weight"])
                if L[k].bias is not None:
                    L[k].bias.data.copy_(w[p + n + ".bias"])
            self.layers.append(L)
        self.ln = nn.LayerNorm(d)
        for m, n in ((self.conv1, "conv1"), (self.conv2, "conv2"), (self.ln, "layer_norm")):
            m.weight.data.copy_(w[f"model.encoder.{n}.weight"])
            m.bias.data.copy_(w[f"model.encoder.{n}.bias"])

    def logmel(self, pcm):
        spec = torch.stft(pcm, NFFT, HOP, window=self.window, return_complex=True)[..., :-1].abs() ** 2
        m = torch.clamp(self.mel @ spec, min=1e-10).log10()
        m = torch.maximum(m, m.amax((1, 2), keepdim=True) - 8.0)
        return (m + 4.0) / 4.0                                        # [B, 80, T]

    def forward(self, pcm, keep=KEEP):
        x = F.gelu(self.conv1(self.logmel(pcm)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        x = x + self.pos[: x.shape[1]]
        B, T, d = x.shape
        for L in self.layers:
            h = L["ln1"](x)
            q = (L["q"](h) * (d // self.heads) ** -0.5).view(B, T, self.heads, -1).transpose(1, 2)
            k = L["k"](h).view(B, T, self.heads, -1).transpose(1, 2)
            v = L["v"](h).view(B, T, self.heads, -1).transpose(1, 2)
            a = torch.softmax(q @ k.transpose(-1, -2), -1) @ v
            x = x + L["o"](a.transpose(1, 2).reshape(B, T, d))
            x = x + L["fc2"](F.gelu(L["fc1"](L["ln2"](x))))
        return self.ln(x)[:, -keep:] if keep else self.ln(x)


def windows(pcm, n_lat):
    """The 2 s window of each latent j: it ends LOOKAHEAD_S after 0.2 j s (zero-padded at both ends)."""
    pad = np.concatenate([np.zeros(WIN, np.float32), pcm, np.zeros(WIN, np.float32)])
    ends = (np.arange(n_lat) * 0.2 + LOOKAHEAD_S) * SR
    return np.stack([pad[int(e):int(e) + WIN] for e in ends])


@torch.no_grad()
def features(model, pcm, n_lat, dev="cuda"):
    w = windows(pcm, n_lat)
    res = []
    for k in range(0, n_lat, 256):      # fp32: on (near) digital silence fp16 gives NaN
        res.append(model(torch.from_numpy(w[k:k + 256]).to(dev)).float().cpu().numpy())
    return np.concatenate(res)


def extract(a):
    say = logger("audio")
    model = WhisperFeat().cuda().eval()
    FEAT.mkdir(parents=True, exist_ok=True)
    vs = videos()[a.shard::a.of]
    for i, v in enumerate(vs):
        f = FEAT / f"{v['id']}.npy"
        if f.exists():
            continue
        pcm, sr = sf.read(str(audio_path(v)), dtype="float32")
        pcm = pcm.mean(1) if pcm.ndim > 1 else pcm
        assert sr == SR, (v["id"], sr)
        np.save(f, features(model, pcm, (v["frames"] + 3) // 4).astype(np.float16))
        if i % 100 == 0:
            say(f"obeležja {i}/{len(vs)}")
    say(f"obeležja gotova: {len(vs)} snimaka")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("extract",))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    extract(ap.parse_args())
