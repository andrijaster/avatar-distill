"""All networks (from own/: ae.py, step.py, step_gan.py, ae_gan.py, syncnet.py), with sizes as parameters.

  Encoder   frame [3,720,416] -> latent [16,90,52] (VAE; training only, any size)
  Decoder   (z_t, z_t+1, phase 0..3) -> frame; pixel shuffle, width w (small: 96 -> ~8 GFLOP/frame)
  Step      HIST latents + Whisper features [40,384] + character (+ AR(1) noise) -> next latent
  Disc      PatchGAN on the half-size frame / a crop;  Patch: AE-GAN discriminator
  SyncNet   mouth crop (5 frames) vs 0.45 s of log-mel, contrastive
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from config import CHARS, HIST, LC, LH, LW


def gn(c):
    """GroupNorm with the largest group count <= min(32, c/4) that divides c (own/: min(32, c/4))."""
    g = min(32, c // 4)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


class Res(nn.Module):
    def __init__(self, a, b=None):
        super().__init__()
        b = b or a
        self.b = nn.Sequential(gn(a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1), gn(b), nn.SiLU(),
                               nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.b(x)


# ---------------------------------------------------------------- autoencoder
class Encoder(nn.Module):
    def __init__(self, ch=(64, 128, 256, 256), win=1):
        super().__init__()
        layers = [nn.Conv2d(3 * win, ch[0], 3, padding=1)]
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [Res(a), Res(a), nn.Conv2d(a, b, 3, stride=2, padding=1)]
        layers += [Res(ch[-1]), Res(ch[-1]), gn(ch[-1]), nn.SiLU(), nn.Conv2d(ch[-1], 2 * LC, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                      # x [B,3,H,W] in 0..1
        mu, logvar = self.net(x * 2 - 1).chunk(2, 1)
        return mu, logvar.clamp(-20, 4)


class ColorEnc(nn.Module):
    """Colour code of a character: one frame (true colours) -> a small global vector (what the palette is).
    Sees the frame at 1/4 size and pools it, so it can tell colours but carries hardly any layout."""

    def __init__(self, cdim=32, c=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(2 * c, 2 * c, 3, 2, 1), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(2 * c, cdim))

    def forward(self, x):                       # [B,3,H,W] in 0..1
        return self.net(F.avg_pool2d(x * 2 - 1, 4))


class Decoder(nn.Module):
    """(z_a, z_b, phase) -> frame (the 4 frames between two keyframe latents).
    cdim > 0: also a colour code (ColorEnc), mixed in with FiLM (scale and shift per channel) at every stage."""

    def __init__(self, w=96, cdim=0, nref=0, nph=4):
        super().__init__()
        self.cdim, self.nref, self.nph = cdim, nref, nph
        if nref:                                # still image of each character (aligned frames: same place as the face)
            self.register_buffer("refimg", torch.zeros(nref, 3, LH * 8, LW * 8))
            self.r_full = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU())
            self.r_half = nn.Sequential(nn.Conv2d(16, w // 4, 3, stride=2, padding=1), nn.SiLU())
            self.r_q = nn.Sequential(nn.Conv2d(w // 4, w // 2, 3, stride=2, padding=1), nn.SiLU())
            self.j_q, self.j_half = nn.Conv2d(w // 2, w // 2, 1), nn.Conv2d(w // 4, w // 4, 1)
            self.refine = nn.Sequential(nn.Conv2d(3 + 16, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 3, padding=1))
            for m in (self.j_q, self.j_half, self.refine[-1]):     # zero: starts as the plain decoder
                nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        if cdim:
            self.film = nn.ModuleList([nn.Linear(cdim, 2 * c) for c in (w, w // 2, w // 4)])
            for f in self.film:
                nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
        self.inp = nn.Conv2d(2 * LC + nph, w, 3, padding=1)
        self.low = nn.Sequential(Res(w), Res(w))
        self.up1 = nn.Sequential(nn.Conv2d(w, w // 2 * 4, 3, padding=1), nn.PixelShuffle(2))
        self.mid = Res(w // 2)
        self.up2 = nn.Sequential(nn.Conv2d(w // 2, w // 4 * 4, 3, padding=1), nn.PixelShuffle(2))
        self.hi = nn.Sequential(nn.SiLU(), nn.Conv2d(w // 4, w // 4, 3, padding=1), nn.SiLU())
        self.out = nn.Sequential(nn.Conv2d(w // 4, 3 * 4, 3, padding=1), nn.PixelShuffle(2))

    def _film(self, x, k, color):
        if not self.cdim:
            return x
        g, b = self.film[k](color).to(x.dtype)[:, :, None, None].chunk(2, 1)
        return x * (1 + g) + b

    def forward(self, za, zb, phase, color=None, ci=None):
        """phase [B] long 0..3, color [B,cdim] (only when cdim > 0), ci [B] long character (only when nref > 0)."""
        p = F.one_hot(phase, self.nph).to(za.dtype)[:, :, None, None].expand(-1, -1, za.shape[2], za.shape[3])
        x = self._film(self.low(self.inp(torch.cat([za, zb, p], 1))), 0, color)
        if self.nref:
            r1 = self.r_full(self.refimg[ci].to(x.dtype))
            r2 = self.r_half(r1)
            x = self._film(self.mid(self.up1(x) + self.j_q(self.r_q(r2))), 1, color)
            x = self._film(self.hi(self.up2(x) + self.j_half(r2)), 2, color)
            o = self.out(x)
            return torch.sigmoid(o + self.refine(torch.cat([o, r1], 1)))
        x = self._film(self.mid(self.up1(x)), 1, color)
        x = self._film(self.hi(self.up2(x)), 2, color)
        return torch.sigmoid(self.out(x))


def expand_window(sd, win):
    """Encoder weights for one frame -> a window of win frames: the old weights go to the middle frame, the other
    frames start at zero, so the encoder starts as the old one."""
    w = sd["net.0.weight"]
    if w.shape[1] == 3 * win:
        return sd
    new = torch.zeros(w.shape[0], 3 * win, *w.shape[2:], dtype=w.dtype, device=w.device)
    new[:, 3 * (win // 2):3 * (win // 2) + 3] = w
    sd = dict(sd)
    sd["net.0.weight"] = new
    return sd


def expand_phases(sd, nph):
    """Decoder weights trained with another number of phases -> nph phases: the phase channels of the first conv
    are interpolated in time (phase p of nph sits at p/nph of the way between two keyframes)."""
    w = sd["inp.weight"]
    old = w.shape[1] - 2 * LC
    if old == nph:
        return sd
    ph = w[:, 2 * LC:]
    new = []
    for p in range(nph):
        t = p * old / nph
        i, f = min(int(t), old - 1), t - min(int(t), old - 1)
        j = min(i + 1, old - 1)
        new.append(ph[:, i] * (1 - f) + ph[:, j] * f)
    sd = dict(sd)
    sd["inp.weight"] = torch.cat([w[:, :2 * LC], torch.stack(new, 1)], 1)
    return sd


# ---------------------------------------------------------------- step
class Attn(nn.Module):
    """Self-attention over the latent grid (optional), cross-attention to the speech tokens, feed-forward."""

    def __init__(self, c, ca, heads=4, self_attn=True):
        super().__init__()
        self.self_attn = self_attn
        if self_attn:
            self.n1, self.sa = nn.LayerNorm(c), nn.MultiheadAttention(c, heads, batch_first=True)
        self.n2, self.ca = nn.LayerNorm(c), nn.MultiheadAttention(c, heads, kdim=ca, vdim=ca, batch_first=True)
        self.n3, self.ff = nn.LayerNorm(c), nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, x, audio):
        B, C, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        if self.self_attn:
            q = self.n1(t)
            t = t + self.sa(q, q, q, need_weights=False)[0]
        t = t + self.ca(self.n2(t), audio, audio, need_weights=False)[0]
        t = t + self.ff(self.n3(t))
        return t.transpose(1, 2).reshape(B, C, h, w)


class AudioEnc(nn.Module):
    def __init__(self, d_in=384, d=192, n=40):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, n, d))
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, 2)

    def forward(self, f):                       # [B,40,384]
        return self.tr(self.inp(f) + self.pos)


def time_embed(t, d=64):
    """Sinusoidal embedding of the flow time t in [0, 1], [B] -> [B, d]."""
    f = torch.exp(torch.arange(d // 2, device=t.device, dtype=torch.float32) * (-math.log(1000.0) / (d // 2)))
    a = t.float()[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Step(nn.Module):
    """U-Net over the latent grid: 90x52 -> 45x26 (cross-attn) -> 23x13 (self + cross-attn) and back.
    Output = newest history latent + predicted change (normalised latents).
    anchor: the character's reference latent (normalised canon, buffer `ref`) is an extra input next to the
      history, so the model always sees what the character looks like and cannot drift away from it.
    flow: flow matching instead of regression. The net predicts the velocity that carries noise to the change
      (scaled by `dscale`); called like the regression model it samples one next latent with `flow_steps` Euler
      steps, so it draws one sharp outcome instead of the average of all possible head / mouth movements."""

    def __init__(self, widths=(96, 144, 192), aud=192, noise_dim=0, n_chars=len(CHARS), anchor=False, flow=False,
                 flow_steps=4, temp=1.0, feat_dim=384):
        super().__init__()
        c1, c2, c3 = widths
        self.feat_dim = feat_dim                # > 384: extra conditioning channels after the Whisper features
        self.noise_dim = noise_dim
        self.anchor, self.flow, self.flow_steps, self.temp = anchor, flow, flow_steps, temp
        if anchor:
            self.register_buffer("ref", torch.zeros(n_chars, LC, LH, LW))
        if flow:
            self.register_buffer("dscale", torch.ones(()))
            self.temb = nn.Sequential(nn.Linear(64, c1), nn.SiLU(), nn.Linear(c1, c1))
            self.temb3 = nn.Linear(c1, c3)
        if noise_dim:
            self.noise = nn.Linear(noise_dim, c3)
            nn.init.zeros_(self.noise.weight), nn.init.zeros_(self.noise.bias)
        self.audio = AudioEnc(d_in=feat_dim, d=aud)
        self.char = nn.Embedding(n_chars, c1)
        self.inp = nn.Conv2d((HIST + int(anchor) + int(flow)) * LC, c1, 3, padding=1)
        self.e1 = Res(c1)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = Res(c2)
        self.a2 = Attn(c2, aud, self_attn=False)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = nn.ModuleList([Res(c3), Attn(c3, aud), Res(c3), Attn(c3, aud)])
        self.u2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.r2 = Res(2 * c2, c2)
        self.a2u = Attn(c2, aud, self_attn=False)
        self.u1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.r1 = Res(2 * c1, c1)
        self.out = nn.Sequential(gn(c1), nn.SiLU(), nn.Conv2d(c1, LC, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight), nn.init.zeros_(self.out[-1].bias)

    def net(self, hist, feat, char, noise=None, xt=None, t=None):
        """The U-Net itself: change of the latent (regression) or velocity at (xt, t) (flow)."""
        a = self.audio(feat[..., :self.feat_dim])     # a model with fewer channels ignores the extra ones
        inp = [hist.flatten(1, 2)]
        if self.anchor:
            inp.append(self.ref[char].to(hist.dtype))
        if self.flow:
            inp.append(xt.to(hist.dtype))
        x = self.inp(torch.cat(inp, 1)) + self.char(char)[:, :, None, None]
        if self.flow:
            te = self.temb(time_embed(t)).to(x.dtype)
            x = x + te[:, :, None, None]
        s1 = self.e1(x)
        s2 = self.a2(self.e2(self.d1(s1)), a)
        m = self.d2(s2)
        if self.flow:
            m = m + self.temb3(te)[:, :, None, None]
        if self.noise_dim:
            if noise is None:
                noise = torch.zeros(m.shape[0], self.noise_dim, device=m.device, dtype=m.dtype)
            m = m + self.noise(noise)[:, :, None, None]
        for blk in self.mid:
            m = blk(m, a) if isinstance(blk, Attn) else blk(m)
        u = self.u2(m)[..., : s2.shape[2], : s2.shape[3]]
        u = self.a2u(self.r2(torch.cat([u, s2], 1)), a)
        u = self.u1(u)[..., : s1.shape[2], : s1.shape[3]]
        u = self.r1(torch.cat([u, s1], 1))
        return self.out(u)

    def forward(self, hist, feat, char, noise=None):   # hist [B,HIST,16,90,52] normalised, feat [B,40,384], char [B]
        if not self.flow:
            return hist[:, -1] + self.net(hist, feat, char, noise)
        B, n = hist.shape[0], self.flow_steps
        x = torch.randn_like(hist[:, -1]) * self.temp
        for i in range(n):                                # Euler from noise (t=0) to the change (t=1)
            t = torch.full((B,), i / n, device=hist.device)
            x = x + self.net(hist, feat, char, None, x, t).to(x.dtype) / n
        return hist[:, -1] + x * self.dscale


class TBlock(nn.Module):
    """Pre-norm transformer block: self-attention, cross-attention to the speech tokens (if ca), feed-forward."""

    def __init__(self, d, heads=4, ca=0):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        if ca:
            self.n2, self.ca = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, kdim=ca, vdim=ca, batch_first=True)
        self.n3, self.ff = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.has_ca = bool(ca)

    def forward(self, x, audio=None):
        q = self.n1(x)
        x = x + self.sa(q, q, q, need_weights=False)[0]
        if self.has_ca:
            x = x + self.ca(self.n2(x), audio, audio, need_weights=False)[0]
        return x + self.ff(self.n3(x))


class StepDiT(nn.Module):
    """Transformer step model, same call as Step (regression only): history -> next latent.
    Every history latent is cut into patch x patch tokens (90x52 -> 23x13 = 299 per latent). Two small blocks
    attend over TIME (the HIST tokens of one place), the result is merged to one token per place, and `depth`
    blocks attend over SPACE and to the speech tokens. A linear layer writes the tokens back to the latent grid and
    a light convolutional head (which also sees the newest latent and its last change) gives the change."""

    def __init__(self, dim=192, depth=8, heads=4, tdim=96, tdepth=2, patch=4, head=64, aud=192, noise_dim=0,
                 n_chars=len(CHARS), feat_dim=384):
        super().__init__()
        self.feat_dim, self.noise_dim, self.patch = feat_dim, noise_dim, patch
        self.anchor = self.flow = self.blink_in = False
        self.gh, self.gw = -(-LH // patch), -(-LW // patch)
        self.embed = nn.Conv2d(LC, tdim, patch, stride=patch)
        self.tpos = nn.Parameter(torch.zeros(1, HIST, tdim))
        self.tblocks = nn.ModuleList([TBlock(tdim, heads) for _ in range(tdepth)])
        self.merge = nn.Linear(HIST * tdim, dim)
        self.pos = nn.Parameter(torch.zeros(1, self.gh * self.gw, dim))
        self.audio = AudioEnc(d_in=feat_dim, d=aud)
        self.char = nn.Embedding(n_chars, dim)
        if noise_dim:
            self.noise = nn.Linear(noise_dim, dim)
            nn.init.zeros_(self.noise.weight), nn.init.zeros_(self.noise.bias)
        self.blocks = nn.ModuleList([TBlock(dim, heads, ca=aud) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.hc = head * 3 // 4
        self.unpatch = nn.Linear(dim, patch * patch * self.hc)
        self.hin = nn.Conv2d(self.hc + 2 * LC, head, 3, padding=1)
        self.hres = Res(head)
        self.out = nn.Sequential(gn(head), nn.SiLU(), nn.Conv2d(head, LC, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight), nn.init.zeros_(self.out[-1].bias)
        nn.init.trunc_normal_(self.tpos, std=0.02), nn.init.trunc_normal_(self.pos, std=0.02)

    def net(self, hist, feat, char, noise=None):
        B, p, N = hist.shape[0], self.patch, self.gh * self.gw
        a = self.audio(feat[..., :self.feat_dim])
        x = F.pad(hist.flatten(0, 1), (0, self.gw * p - LW, 0, self.gh * p - LH), mode="replicate")
        t = self.embed(x).flatten(2).view(B, HIST, -1, N).permute(0, 3, 1, 2).reshape(B * N, HIST, -1)
        t = t + self.tpos.to(t.dtype)
        for blk in self.tblocks:
            t = blk(t)
        x = self.merge(t.reshape(B, N, -1)) + self.pos.to(t.dtype) + self.char(char)[:, None]
        if self.noise_dim:
            if noise is None:
                noise = torch.zeros(B, self.noise_dim, device=x.device, dtype=x.dtype)
            x = x + self.noise(noise.to(x.dtype))[:, None]
        for blk in self.blocks:
            x = blk(x, a)
        u = self.unpatch(self.norm(x)).view(B, self.gh, self.gw, p, p, self.hc)
        u = u.permute(0, 5, 1, 3, 2, 4).reshape(B, self.hc, self.gh * p, self.gw * p)[:, :, :LH, :LW]
        new = hist[:, -1]
        u = self.hres(self.hin(torch.cat([u, new, new - hist[:, -2]], 1)))
        return self.out(u)

    def forward(self, hist, feat, char, noise=None):
        return hist[:, -1] + self.net(hist, feat, char, noise)


def make_step(cfg, noise_dim=0):
    if cfg.get("arch") == "dit":
        return StepDiT(aud=cfg["aud"], noise_dim=noise_dim, feat_dim=cfg.get("feat_dim", 384), **cfg["dit"])
    return Step(widths=tuple(cfg["step"]), aud=cfg["aud"], noise_dim=noise_dim, anchor=cfg.get("anchor", False),
                flow=cfg.get("flow", False), flow_steps=cfg.get("flow_steps", 4), temp=cfg.get("temp", 1.0),
                feat_dim=cfg.get("feat_dim", 384))


def load_expand(model, sd):
    """load_state_dict(strict=False) that also takes a checkpoint whose input conv has fewer channels (a model
    without anchor / flow input): its weights go to the first channels, the new ones start at zero."""
    own = model.state_dict()
    sd = dict(sd)
    for k, v in list(sd.items()):
        if k in own and own[k].shape != v.shape:
            assert k in ("inp.weight", "audio.inp.weight") and own[k].shape[1] > v.shape[1], (k, own[k].shape, v.shape)
            w = torch.zeros_like(own[k])
            w[:, : v.shape[1]] = v
            sd[k] = w
    return model.load_state_dict(sd, strict=False)


# ---------------------------------------------------------------- discriminators
class Disc(nn.Module):
    """PatchGAN; half=True looks at the 2x downscaled input (shapes), False at full size (texture)."""

    def __init__(self, c=64, half=True, sn=True):
        super().__init__()
        self.half = half
        sn = spectral_norm if sn else (lambda m: m)     # sn=False: train with an R1 penalty instead
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(c, 2 * c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(2 * c, 4 * c, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(4 * c, 4 * c, 3, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(4 * c, 1, 3, 1, 1)))

    def forward(self, x):                       # x in 0..1
        return self.net((F.avg_pool2d(x, 2) if self.half else x) * 2 - 1)


# ---------------------------------------------------------------- lip-sync judge
NF = 5                                          # frames per sync window (250 ms)
A_BEFORE, A_AFTER = 0.10, 0.10
A_LEN = int((NF * 0.05 + A_BEFORE + A_AFTER) * 16000)     # 7200 samples


class SyncNet(nn.Module):
    def __init__(self, d=256):
        super().__init__()

        def blk(a, b, s):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.BatchNorm2d(b), nn.ReLU())
        self.v = nn.Sequential(blk(3 * NF, 64, 1), blk(64, 128, 2), blk(128, 128, 1), blk(128, 256, 2),
                               blk(256, 256, 1), blk(256, 512, 2), blk(512, 512, 2), nn.AdaptiveAvgPool2d(1),
                               nn.Flatten(), nn.Linear(512, d))
        self.a = nn.Sequential(blk(1, 64, 1), blk(64, 128, 2), blk(128, 256, 2), blk(256, 256, 1),
                               blk(256, 512, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, d))
        self.scale = nn.Parameter(torch.tensor(10.0))

    def video(self, mouths):                    # [B,5,3,h,w] in 0..1
        return F.normalize(self.v(mouths.flatten(1, 2) * 2 - 1), dim=-1)

    def audio(self, mel):                       # [B,80,T]
        return F.normalize(self.a(mel[:, None]), dim=-1)
