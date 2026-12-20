#!/usr/bin/env python
"""
finetune_lama.py - fine-tune the pretrained LaMa generator (TorchScript big-lama.pt) on YOUR road-photo training split, so that the LaMa
baseline in Chapter 5 is no longer out-of-domain. Model E is trained on exactly this data; this gives LaMa the same data and masks.

  python finetune_lama.py --manifest occ_dataset/manifest_photos.json --data-root occ_dataset --lama-weights big-lama.pt \
      --out lama_ft --epochs 10 --batch 8 --lr 1e-5
  python compare_inpainters.py ... --lama-weights big-lama.pt --lama-ft-weights lama_ft/lama_ft_best.pt --tag recon_cmp_ft

What is trained and how (state this in the thesis)
  * starting point: pretrained big-lama generator; ALL generator weights are fine-tuned (BatchNorm layers kept in eval mode by default)
  * data: crops (256 px, square, around every ground-truth sign box) of the TRAIN photographs at all 8 occlusion levels; input = occluded
    crop, mask = exact occluder mask dilated by --dil-px (4, as in the pipeline paste-back), target = clean crop. Validation photos pick the
    best epoch; the test split is never touched here.
  * loss: L1 inside the filled (dilated-mask) region + --w-known * L1 outside it on the generator output + optional VGG16 perceptual loss
    (--w-perc, needs torchvision weights; default 0). NO adversarial / feature-matching losses: this is NOT LaMa's original training
    recipe, so describe the result as "LaMa fine-tuned with reconstruction losses on the road-photo training split".
  * the output is composited as in evaluation: filled = D * G(x, D) + (1 - D) * x.
Safety: torch.jit.load runs code stored in the file; only load big-lama.pt from a source you trust and verify its checksum.
If the startup gradient check reports 0 trainable parameters, the export is inference-only: use the original LaMa repository instead.
"""
import os, json, time, argparse, random
import numpy as np, cv2, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pipeline_utils as U

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 256


def rd(path, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(path, flag)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if flag == cv2.IMREAD_COLOR else im


def dilate(m, px):
    if px <= 0:
        return m.copy()
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0


class CropSet(Dataset):
    """one item = (occluded crop, clean crop, dilated mask, exact mask) for one ground-truth box of one occluded photo record."""
    def __init__(self, recs, a):
        self.a, self.items = a, []
        for r in recs:
            clean_p = os.path.join(a.data_root, r["clean_path"])
            im = cv2.imread(clean_p)
            if im is None:
                continue
            H, W = im.shape[:2]
            for k, o in enumerate(U.parse_voc(os.path.join(a.xml, r["stem"] + ".xml"), W, H)):
                if o[0] in U.CLASSES and max(o[3] - o[1], o[4] - o[2]) >= a.min_side:
                    self.items.append((r, o[1:]))
        print(f"  {len(self.items)} crops from {len(recs)} photo records")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, b = self.items[i]
        a = self.a
        clean = rd(os.path.join(a.data_root, r["clean_path"])); occ = rd(os.path.join(a.data_root, r["occ_path"]))
        mk = rd(os.path.join(a.data_root, r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        m3 = np.repeat(((mk > 127) * 255).astype(np.uint8)[:, :, None], 3, 2)
        co, _ = U.crop_square(occ, b, S, 0.0); cc, _ = U.crop_square(clean, b, S, 0.0)
        cm = U.crop_square(m3, b, S, 0.0)[0][:, :, 0] > 127
        D = dilate(cm, a.dil_px)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div(255)
        return t(co), t(cc), torch.from_numpy(D.astype(np.float32))[None], torch.from_numpy(cm.astype(np.float32))[None]


class Wrap:
    """calls the scripted generator and returns the composited image in 0-1 (handles exports that return 0-255)."""
    def __init__(self, net):
        self.net, self.scale = net, 1.0

    def calibrate(self, x, m):
        with torch.no_grad():
            self.scale = 255.0 if float(self.net(x, m).max()) > 1.5 else 1.0

    def __call__(self, x, D):
        y = self.net(x, D)
        y = y / self.scale
        return D * y + (1 - D) * x, y


class VGGPerc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        v = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in v.parameters():
            p.requires_grad_(False)
        self.v = v
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        return F.l1_loss(self.v((a - self.mu) / self.sd), self.v((b - self.mu) / self.sd))


def loss_fn(out, y_raw, x, clean, D, a, perc):
    hole = (torch.abs(out - clean) * D).sum() / (D.sum() * 3 + 1e-6)
    known = (torch.abs(y_raw - clean) * (1 - D)).sum() / ((1 - D).sum() * 3 + 1e-6)
    tot = a.w_hole * hole + a.w_known * known
    if perc is not None:
        tot = tot + a.w_perc * perc(out, clean)
    return tot, hole.detach(), known.detach()


@torch.no_grad()
def validate(W, dl, a):
    se, n = 0.0, 0
    for co, cc, D, cm in dl:
        co, cc, D, cm = co.to(DEVICE), cc.to(DEVICE), D.to(DEVICE), cm.to(DEVICE)
        out, _ = W(co, D)
        se += float((((out - cc) * 255) ** 2 * cm).sum()); n += float(cm.sum()) * 3
    return 10 * np.log10(255.0 ** 2 / max(se / max(n, 1), 1e-9))        # PSNR inside the exact occluder mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--xml", default="e"); ap.add_argument("--min-side", type=int, default=32)
    ap.add_argument("--lama-weights", required=True); ap.add_argument("--out", default="lama_ft")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--dil-px", type=int, default=4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--w-hole", type=float, default=1.0); ap.add_argument("--w-known", type=float, default=0.1)
    ap.add_argument("--w-perc", type=float, default=0.0); ap.add_argument("--train-bn", action="store_true")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0, help="debug: use only N records per split")
    ap.add_argument("--clip", type=float, default=1.0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    man = json.load(open(a.manifest))
    sub = lambda k: man[k][:a.limit] if a.limit else man[k]
    print("building datasets"); tr = CropSet(sub("train"), a); va = CropSet(sub("val"), a)
    dl_tr = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    dl_va = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers)

    net = torch.jit.load(a.lama_weights, map_location=DEVICE)
    for p in net.parameters():
        p.requires_grad_(True)
    params = [p for p in net.parameters()]
    print(f"generator parameters: {sum(p.numel() for p in params):,} in {len(params)} tensors")
    net.train()
    if not a.train_bn:                                  # small batches: keep BatchNorm statistics fixed
        for m in net.modules():
            if "BatchNorm" in getattr(m, "original_name", type(m).__name__):
                m.eval()
    W = Wrap(net)
    perc = VGGPerc().to(DEVICE) if a.w_perc > 0 else None

    co, cc, D, _ = next(iter(dl_tr)); co, cc, D = co.to(DEVICE), cc.to(DEVICE), D.to(DEVICE)
    W.calibrate(co, D)
    out, y = W(co, D)
    l, _, _ = loss_fn(out, y, co, cc, D, a, perc); l.backward()
    ng = sum(1 for p in params if p.grad is not None and float(p.grad.abs().sum()) > 0)
    print(f"[check] output scale {W.scale:g}; loss {float(l.detach()):.4f}; parameters receiving gradient: {ng}/{len(params)}")
    if ng == 0:
        raise SystemExit("No gradient reaches the parameters: this export is inference-only. Use the original LaMa repository for fine-tuning.")
    for p in params:
        p.grad = None

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    p0 = validate(W, dl_va, a)
    print(f"epoch  0 | val PSNR inside occluder (pretrained LaMa) {p0:.3f} dB")
    best, log, t0 = p0, [dict(epoch=0, val_psnr_hidden=p0)], time.time()
    net.save(os.path.join(a.out, "lama_ft_epoch0.pt"))
    for ep in range(1, a.epochs + 1):
        net.train()
        if not a.train_bn:
            for m in net.modules():
                if "BatchNorm" in getattr(m, "original_name", type(m).__name__):
                    m.eval()
        tl = th = tk = 0.0
        for i, (co, cc, D, _) in enumerate(dl_tr):
            co, cc, D = co.to(DEVICE), cc.to(DEVICE), D.to(DEVICE)
            out, y = W(co, D)
            l, h, k = loss_fn(out, y, co, cc, D, a, perc)
            opt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step(); sched.step()
            tl += float(l.detach()); th += float(h); tk += float(k)
        n = len(dl_tr); pv = validate(W, dl_va, a)
        log.append(dict(epoch=ep, train_loss=tl / n, train_hole_l1=th / n, train_known_l1=tk / n, val_psnr_hidden=pv))
        print(f"epoch {ep:2d} | train loss {tl / n:.4f} (hole L1 {th / n:.4f}) | val PSNR inside occluder {pv:.3f} dB | {(time.time() - t0) / 60:.1f} min")
        if pv > best:
            best = pv; net.save(os.path.join(a.out, "lama_ft_best.pt")); print("   saved best")
    net.save(os.path.join(a.out, "lama_ft_last.pt"))
    if not os.path.exists(os.path.join(a.out, "lama_ft_best.pt")):
        print("validation never improved on the pretrained model: lama_ft_best.pt not written (use the pretrained weights)")
    json.dump(dict(args=vars(a), log=log, best_val_psnr_hidden=best, minutes=(time.time() - t0) / 60), open(os.path.join(a.out, "finetune_log.json"), "w"), indent=2)
    print(f"done. best validation PSNR inside occluder {best:.3f} dB (pretrained {p0:.3f}); weights in {a.out}/")


if __name__ == "__main__":
    main()
