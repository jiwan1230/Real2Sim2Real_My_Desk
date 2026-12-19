"""Train the ring landmark network on data/key_kp/{train,val} (key_kp_data.py) on the laptop GPU.

Loss: L1 on the soft-argmax landmarks (crop px; the lateral pair matched either way round), a heatmap term that
pulls each softmax toward a Gaussian at the label (sigma 1.5 cells, keeps the distribution sharp), and BCE on
visibility. Augmentation on the GPU: brightness, contrast, colour gains, noise and random occluding boxes.
Reported on val: landmark error in full-resolution pixels (crop px / crop scale), all and visible-only.

    python key_kp_train.py [--epochs 30] [--batch 24] [--data data/key_kp_wide[,data/key_kp_drop]] [--out ...]
Several data sets (comma-separated) are concatenated. Views of a "flat" ring (key_kp_data --ring drop) train only
the visibility head (all invisible), not the landmark terms.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import key_skill as ks
from key_kp_net import STRIDE, KeypointNet

DATA = ks.ROOT / "data/key_kp"


def load(split, data=DATA):
    parts = []
    for p in (data if isinstance(data, (list, tuple)) else [data]):
        z = np.load(Path(p) / split / "data.npz")
        flat = z["flat"] if "flat" in z.files else np.zeros(len(z["kp"]), bool)
        parts.append((torch.from_numpy(z["img"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(z["kp"]),
                      torch.from_numpy(z["vis"]).float(), torch.from_numpy(z["A"][:, 0, 0]).float(),
                      torch.from_numpy(flat.astype(bool))))
    return tuple(torch.cat(t) for t in zip(*parts))


def augment(x, g):
    B = x.shape[0]
    x = x.float() / 255
    x = x * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.7, 1.3, generator=g)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.25, generator=g) + m
    x = x * torch.empty(B, 3, 1, 1, device=x.device).uniform_(0.9, 1.1, generator=g)
    x = x + torch.randn(x.shape, device=x.device, generator=g) * 0.02
    H = x.shape[-1]
    for i in range(B):                                          # an occluding box in a third of the images
        if torch.rand(1, generator=g, device=x.device).item() < 0.33:
            s = int(torch.randint(30, 110, (1,), generator=g, device=x.device))
            u, v = (int(t) for t in torch.randint(0, H - s, (2,), generator=g, device=x.device))
            x[i, :, v:v + s, u:u + s] = torch.rand(3, 1, 1, generator=g, device=x.device)
    return x.clamp(0, 1)


def matched(pred, kp):
    """Labels with the lateral pair swapped where that fits the prediction better."""
    sw = kp[:, [0, 1, 3, 2]]
    keep = (pred[:, 2:] - kp[:, 2:]).abs().sum((1, 2)) <= (pred[:, 2:] - sw[:, 2:]).abs().sum((1, 2))
    return torch.where(keep[:, None, None], kp, sw)


def losses(h, pred, vlog, kp, vis, flat):
    kp = matched(pred.detach(), kp)
    ok = (~flat).float()[:, None]
    l1 = ((pred - kp).abs().sum(-1) * ok).sum() / (ok.sum() * 4).clamp_min(1)
    B, K, H, W = h.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=h.device), torch.arange(W, device=h.device), indexing="ij")
    c = (kp - (STRIDE - 1) / 2) / STRIDE
    tgt = torch.exp(-((xs - c[..., 0, None, None]) ** 2 + (ys - c[..., 1, None, None]) ** 2) / (2 * 1.5 ** 2))
    tgt = tgt / tgt.sum((2, 3), keepdim=True).clamp_min(1e-9)
    logp = F.log_softmax(h.float().flatten(2), -1)
    hm = (-(tgt.flatten(2) * logp).sum(-1) * ok).sum() / (ok.sum() * 4).clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(vlog.float(), vis)
    return l1, hm, bce


@torch.no_grad()
def evaluate(net, data, dev, bs=48):
    net.eval()
    img, kp, vis, scale, flat = data
    errs, vacc = [], []
    for i in range(0, len(img), bs):
        _, pred, vlog = net(img[i:i + bs].to(dev))
        k = kp[i:i + bs].to(dev)
        k = matched(pred, k)
        errs.append(((pred - k).norm(dim=-1) / scale[i:i + bs, None].to(dev)).cpu())
        vacc.append(((vlog > 0).float() == vis[i:i + bs].to(dev)).float().cpu())
    net.train()
    err = torch.cat(errs).numpy()
    err[flat.numpy()] = np.nan                                  # no landmarks on a flat ring
    return err, torch.cat(vacc).numpy(), vis.numpy().astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=None, help="default: model.pt in --data")
    args = ap.parse_args()
    data = [ks.ROOT / p for p in args.data.split(",")]
    args.out = args.out or str(data[0] / "model.pt")
    dev = "cuda"
    torch.manual_seed(0)
    g = torch.Generator(device=dev).manual_seed(0)
    train, val = load("train", data), load("val", data)
    print(f"train {len(train[0])} views, val {len(val[0])} views")
    net = KeypointNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train[0]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    t0, best = time.time(), 1e9
    for ep in range(args.epochs):
        perm = torch.randperm(len(train[0]))
        tot = np.zeros(3)
        for b in range(len(perm) // args.batch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            x = augment(train[0][idx].to(dev, non_blocking=True), g)
            with torch.autocast("cuda", dtype=torch.float16):
                h, pred, vlog = net(x)
            l1, hm, bce = losses(h, pred, vlog, train[1][idx].to(dev), train[2][idx].to(dev), train[4][idx].to(dev))
            loss = l1 + 2.0 * hm + bce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += [l1.item(), hm.item(), bce.item()]
        err, vacc, vis = evaluate(net, val, dev)
        med = np.nanmedian(err, 0)
        print(f"epoch {ep + 1:2d} {time.time() - t0:5.0f} s  train L1 {tot[0] / (b + 1):.2f} crop px  "
              f"val error (full-res px) median top {med[0]:.2f} bottom {med[1]:.2f} lat {med[2]:.2f}/{med[3]:.2f}, "
              f"top P95 {np.nanpercentile(err[:, 0], 95):.2f}; visibility acc {vacc.mean():.3f}", flush=True)
        if med[0] < best:
            best = med[0]
            torch.save(net.state_dict(), args.out)
    err, vacc, vis = evaluate(net, val, dev)
    print(f"final (last epoch): visible-only median {[float(np.nanmedian(err[vis[:, k], k])) for k in range(4)]}, "
          f"P95 {[float(np.nanpercentile(err[vis[:, k], k], 95)) for k in range(4)]}; best top median {best:.2f} px saved to {args.out}")


if __name__ == "__main__":
    main()
