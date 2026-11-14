"""Teach the decoder to draw from the latents the L1 step model actually makes (not only from the teacher's).

The step model (L1, frozen) predicts K latents from the true history and the audio; the decoder turns them into
frames and is trained against the true InfiniteTalk frames (pixel L1 with heavy mouth weight, LPIPS on the whole
frame and on the mouth crop, optional mouth discriminator). The decoder is not in the rollout loop (the history is
latents only), so this cannot cause drift over time; it only changes how the latents are drawn: the averaged,
blurry mouth latents of L1 get clean lips and teeth.

    python dec_ft.py --tag R1 [--hours 3] [--gan-mouth 0.05]
-> models/dec_<tag>.pt (same format as ae_gan.pt: cfg, enc, dec), usable as render.py --ae, or as
   "step.pt|models/dec_<tag>.pt" in compare.py / drift.py / langs.py.
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CHARS, HIST, LC, LH, LW, MODELS, Clock, hybrid_masks, logger
from nets import Decoder, Disc, make_step, expand_phases
from config import NPH, endless
from step import Stats
from step3 import Samples, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step", default=str(MODELS / "step.pt"))
    ap.add_argument("--ae", default=str(MODELS / "ae_gan.pt"))
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--unroll", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mouth-w", type=float, default=6.0, help="pixel-loss weight inside the mouth box (eyes 3, rest 1)")
    ap.add_argument("--lpips", type=float, default=1.0)
    ap.add_argument("--lpips-mouth", type=float, default=1.0)
    ap.add_argument("--gan-mouth", type=float, default=0.0)
    ap.add_argument("--gan-face", type=float, default=0.0,
                    help="hinge GAN on the whole frame (two patch discriminators, full size + half, as ae.py gan): texture")
    ap.add_argument("--gan-start", type=int, default=1000)
    ap.add_argument("--temporal-pool", type=int, default=1,
                    help="temporal loss on frames averaged over NxN pixels: film grain (different in every frame, cannot be "
                         "predicted) averages out and the loss sees the motion, not the noise")
    ap.add_argument("--temporal", type=float, default=0.0,
                    help="anti-flicker: L1 between the change fake(t)->fake(t+1) and real(t)->real(t+1), same region"
                         " weights as the pixel loss (eyes 3, mouth --mouth-w)")
    ap.add_argument("--gan-crop", choices=("frame", "head"), default="frame",
                    help="whole-frame discriminators see the whole frame or only the head box (no flat background)")
    ap.add_argument("--gan-r1", type=float, default=0.0,
                    help=">0: discriminators without spectral norm, R1 penalty (gamma) on real crops every 4 steps;"
                         " spectral-norm PatchGANs barely tell L1-blurred frames from real ones (D loss stays ~4)")
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--gan-dino", choices=("", "small", "base"), default="",
                    help="--gan-face discriminator = trainable heads on frozen DINOv3 features (ddisc.py) instead of"
                         " the two PatchGANs")
    ap.add_argument("--gan-dino-eyes", type=float, default=0.0, help="weight of a DINOv3 discriminator on the eye box (2x)")
    ap.add_argument("--gan-dino-mouth", type=float, default=0.0,
                    help="weight of a second DINOv3 discriminator on the mouth box (2x upscaled), same backbone")
    ap.add_argument("--teacher-share", type=float, default=0.25,
                    help="share of batches drawn from the teacher's latents (keeps the decoder good on real latents)")
    ap.add_argument("--mouth", default="", help="hybrid mouth model (step3 ckpt): the decoder learns L1 + its mouth region")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--ref", action="store_true", help="decoder also sees the character's still image (data/ref_<ch>.png, aligned frames of stab.py) and can copy skin / hair / eye detail from it")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    name = f"dec_{a.tag}"
    say = logger(name)
    st = Stats(dev)
    ck = torch.load(a.step, map_location=dev)
    step_m = make_step(ck["cfg"], ck.get("noise_dim", 0)).to(dev).eval().requires_grad_(False)
    step_m.load_state_dict(ck["model"])
    mouth_m, mask = None, None
    if a.mouth:                                 # same hybrid as render.py: L1 history, mouth region from this model
        mk = torch.load(a.mouth, map_location=dev)
        mouth_m = make_step(mk["cfg"], mk.get("noise_dim", 0)).to(dev).eval().requires_grad_(False)
        mouth_m.load_state_dict(mk["model"])
        m_nd = mk.get("noise_dim", 0)
        mask = hybrid_masks().to(dev)                     # [n_chars,1,LH,LW]
    dck = torch.load(a.ae, map_location=dev)
    nref = dck["cfg"].get("nref", 0) or (len(CHARS) if a.ref else 0)
    dec = Decoder(dck["cfg"]["dec"], nref=nref, nph=NPH).to(dev)
    miss = dec.load_state_dict(expand_phases(dck["dec"], NPH), strict=False)
    assert all(k.startswith(("refimg", "r_", "j_", "refine")) for k in miss.missing_keys) and not miss.unexpected_keys, miss
    if nref and "refimg" in miss.missing_keys:
        from torchvision.io import read_image        # not cv2 here: cv2 used before the DataLoader forks -> segfault
        from config import DATA
        for i, ch in enumerate(CHARS):
            dec.refimg[i] = read_image(str(DATA / f"ref_{ch}.png"))[:3].float().to(dev) / 255
    cfg_out = dict(dck["cfg"], nref=nref, nph=NPH)
    import lpips
    perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    disc = Disc(half=False).to(dev) if a.gan_mouth else None
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.5, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.5, 0.99)) if disc else None
    sn = a.gan_r1 == 0
    dfs, dcrop, dw = [], [], []                 # whole-frame / head discriminators, their crop, their weight
    if a.gan_dino:
        from ddisc import DinoDisc, backbone
        bb = backbone(a.gan_dino).to(dev)
        if a.gan_face:
            dfs, dcrop, dw = dfs + [DinoDisc(bb).to(dev)], dcrop + ["head"], dw + [a.gan_face]
        if a.gan_dino_mouth:
            dfs, dcrop, dw = dfs + [DinoDisc(bb).to(dev)], dcrop + ["mouth2"], dw + [a.gan_dino_mouth]
        if a.gan_dino_eyes:
            dfs, dcrop, dw = dfs + [DinoDisc(bb).to(dev)], dcrop + ["eyes2"], dw + [a.gan_dino_eyes]
    elif a.gan_face:
        dfs, dcrop, dw = [Disc(half=False, sn=sn).to(dev), Disc(half=True, sn=sn).to(dev)], ["head"] * 2, [a.gan_face] * 2
    opt_f = torch.optim.AdamW([q for d in dfs for q in d.parameters()], lr=a.d_lr, betas=(0.5, 0.99)) if dfs else None
    last = MODELS / f"{name}_last.pt"
    step, elapsed = 0, 0.0
    if last.exists():
        s = torch.load(last, map_location=dev)
        dec.load_state_dict(s["dec"]), opt.load_state_dict(s["opt"])
        if disc:
            disc.load_state_dict(s["disc"]), opt_d.load_state_dict(s["opt_d"])
        if dfs and "dfs" in s:
            [d.load_state_dict(x) for d, x in zip(dfs, s["dfs"])], opt_f.load_state_dict(s["opt_f"])
        step, elapsed = s["step"], s["elapsed"]
        say(f"nastavljam od koraka {step} ({elapsed / 3600:.2f} h)")
    else:
        say(f"start: step {a.step} (zamrznut), dekoder {a.ae}; usta x{a.mouth_w}, LPIPS {a.lpips}/{a.lpips_mouth}, "
            f"GAN usta {a.gan_mouth}, GAN kadar {a.gan_face} ({a.gan_crop}, R1 {a.gan_r1}, D lr {a.d_lr}, DINOv3 {a.gan_dino or '-'}, DINO usta {a.gan_dino_mouth}), učitelj {a.teacher_share}, usta-model {a.mouth or '-'}, slika lika {nref > 0}")
    B_ = {ci: boxes(ch) for ci, ch in enumerate(CHARS)}
    H_, W_ = 720, 416
    pw = torch.ones(len(CHARS), 1, H_, W_, device=dev)
    for ci in range(len(CHARS)):
        y0, y1, x0, x1 = B_[ci]["eye"]
        pw[ci, :, y0:y1, x0:x1] = 3.0
        y0, y1, x0, x1 = B_[ci]["mouth"]
        pw[ci, :, y0:y1, x0:x1] = a.mouth_w

    def mouth(img, ci):
        return torch.stack([img[b, :, B_[c]["mouth"][0]:B_[c]["mouth"][1], B_[c]["mouth"][2]:B_[c]["mouth"][3]]
                            for b, c in enumerate(ci.tolist())])

    def head(img, ci):
        if a.gan_crop == "frame":
            return img
        return torch.stack([img[b, :, B_[c]["head"][0]:B_[c]["head"][1], B_[c]["head"][2]:B_[c]["head"][3]]
                            for b, c in enumerate(ci.tolist())])

    def mouth2(img, ci):
        return F.interpolate(mouth(img, ci), scale_factor=2, mode="bilinear", align_corners=False)

    def eyes2(img, ci):
        e = torch.stack([img[b, :, B_[c]["eye"][0]:B_[c]["eye"][1], B_[c]["eye"][2]:B_[c]["eye"][3]]
                         for b, c in enumerate(ci.tolist())])
        return F.interpolate(e, scale_factor=2, mode="bilinear", align_corners=False)

    CROP = dict(head=head, mouth2=mouth2, eyes2=eyes2)

    def save(path, extra=None):
        d = dict(cfg=cfg_out, enc=dck["enc"], dec=dec.state_dict(), step=step, elapsed=clock.elapsed)
        torch.save(dict(d, **(extra or {})), path)

    K = a.unroll
    dl = endless(DataLoader(Samples(K, 4242 + sum(map(ord, a.tag)), pairs=a.temporal > 0), batch_size=a.bs, num_workers=a.workers,
                         pin_memory=True, prefetch_factor=4))
    clock, t_save, hist = Clock(a.hours, elapsed), time.time(), []
    gen = torch.Generator().manual_seed(7)
    while clock.running():
        lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * clock.frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        ci, h, f, ph, frames, _, _, *nxt = next(dl)
        ci, f, ph = ci.to(dev), f.to(dev), ph.to(dev)
        B = h.shape[0]
        x = st.norm(h.to(dev).flatten(0, 1)).view(B, HIST + K, LC, LH, LW)
        real = frames.to(dev).float().flatten(0, 1) / 255
        teacher = torch.rand(1, generator=gen).item() < a.teacher_share
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if teacher:
                zs = [st.raw(x[:, HIST - 1 + k]) for k in range(K + 1)]
            else:                                   # what L1 makes from the true history and the audio
                hist_l, zs = x[:, :HIST], [st.raw(x[:, HIST - 1])]
                for k in range(K):
                    p = step_m(hist_l, f[:, k], ci, None).float()
                    draw = p
                    if mouth_m is not None:
                        em = torch.randn(B, m_nd, device=dev) if m_nd else None
                        draw = p + mask[ci] * (mouth_m(hist_l, f[:, k], ci, em).float() - p)
                    zs.append(st.raw(draw))
                    hist_l = torch.cat([hist_l[:, 1:], p[:, None]], 1)
        za = torch.stack(zs[:K], 1).flatten(0, 1).float()
        zb = torch.stack(zs[1:], 1).flatten(0, 1).float()
        cik = ci.repeat_interleave(K)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = dec(za, zb, ph.flatten(), ci=cik).float()
            l_pix = ((fake - real).abs() * pw[cik]).mean()
            l_tmp = torch.zeros((), device=dev)
            if a.temporal:                              # the frame after each one: same pair, next phase, or next pair
                Z = torch.stack(zs, 1).float()
                phf = ph.flatten()
                bb = torch.arange(B, device=dev).repeat_interleave(K)
                ia = torch.arange(K, device=dev).repeat(B) + (phf == NPH - 1).long()
                fake2 = dec(Z[bb, ia], Z[bb, ia + 1], (phf + 1) % NPH, ci=cik).float()
                real2 = nxt[0].to(dev).float().flatten(0, 1) / 255
                dd = ((fake2 - fake) - (real2 - real)) * pw[cik]
                l_tmp = (F.avg_pool2d(dd, a.temporal_pool) if a.temporal_pool > 1 else dd).abs().mean()
            l_perc = perc(fake * 2 - 1, real * 2 - 1).mean()
            fm, rm = mouth(fake, cik), mouth(real, cik)
            l_pm = perc(F.interpolate(fm, scale_factor=2, mode="bilinear") * 2 - 1,
                        F.interpolate(rm, scale_factor=2, mode="bilinear") * 2 - 1).mean()
            l_g = -disc(fm).mean() if disc and step > 500 else torch.zeros((), device=dev)
            l_gf = (sum(-w * d(CROP[c](fake, cik)).mean() for d, c, w in zip(dfs, dcrop, dw))
                    if dfs and step > a.gan_start else torch.zeros((), device=dev))
            loss = l_pix + a.lpips * l_perc + a.lpips_mouth * l_pm + a.gan_mouth * l_g + l_gf + a.temporal * l_tmp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()
        l_d = l_df = torch.zeros(())
        if disc:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_d = F.relu(1 - disc(rm)).mean() + F.relu(1 + disc(fm.detach())).mean()
            opt_d.zero_grad(set_to_none=True)
            l_d.backward()
            opt_d.step()
        if dfs and step > 200:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pairs = [(CROP[c](real, cik), CROP[c](fake.detach(), cik)) for c in dcrop]
                l_df = sum(F.relu(1 - d(r)).mean() + F.relu(1 + d(f)).mean() for d, (r, f) in zip(dfs, pairs))
            l_r1 = torch.zeros((), device=dev)
            if a.gan_r1 and step % 4 == 0:              # lazy R1 on real crops (fp32), one logit per sample
                for d, (r, _) in zip(dfs, pairs):
                    rr = r.detach().float().requires_grad_(True)
                    g, = torch.autograd.grad(d(rr).flatten(1).mean(1).sum(), rr, create_graph=True)
                    l_r1 = l_r1 + a.gan_r1 / 2 * 4 * g.pow(2).flatten(1).sum(1).mean()
            opt_f.zero_grad(set_to_none=True)
            (l_df + l_r1).backward()
            opt_f.step()
        step += 1
        hist.append((l_pix.item(), l_perc.item(), l_pm.item(), (l_g + l_gf).item(), l_d.item() + l_df.item(), l_tmp.item()))
        if step % 200 == 0:
            m = torch.tensor(hist).mean(0).tolist()
            hist = []
            say(f"korak {step:6d}  {clock.elapsed / 3600:.2f} h  piksel {m[0]:.4f}  LPIPS {m[1]:.4f}  LPIPS usta {m[2]:.4f}"
                + (f"  G {m[3]:.3f}  D {m[4]:.3f}" if disc or dfs else "") + (f"  vreme {m[5]:.4f}" if a.temporal else ""))
        if time.time() - t_save > 1800 or not clock.running():
            t_save = time.time()
            save(MODELS / f"{name}.pt")
            extra = dict(opt=opt.state_dict())
            if disc:
                extra.update(disc=disc.state_dict(), opt_d=opt_d.state_dict())
            if dfs:
                extra.update(dfs=[d.state_dict() for d in dfs], opt_f=opt_f.state_dict())
            save(last, extra)
            say(f"  sačuvano {name}.pt")
    say(f"kraj: korak {step}")


if __name__ == "__main__":
    main()
