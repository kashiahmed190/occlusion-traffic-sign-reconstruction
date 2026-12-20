#!/usr/bin/env python
"""
train_occdet_robust.py
======================
OccDet-Net trained to generalise to UNSEEN FOLIAGE. occlusion_detector.py is imported, not modified.

What is added (each part can be switched off, for an ablation):
  1. foliage painting   with probability --paint-p the sample is rebuilt: the CLEAN crop is repainted with procedurally drawn
                        foliage of a random style from --styles (make_foliage_testset.py), at the sample's own level, and the
                        exact mask comes from the painting. The remaining samples are the original generator's foliage.
  2. recolour           as train_occdet_recolour.py (hue rotation of the occluder pixels), probability --recolour-p.
  3. clean-crop head    training-only decoder head that rebuilds the CLEAN crop from the occluded one (L1, occluded pixels
                        weighted x3). To rebuild the sign the encoder must know what the sign looks like.  --recon-w 0 = off
  4. sign-class head    training-only head predicting the sign class from the occluded crop.              --cls-w 0 = off

The extra heads are dropped when saving: best_occdet.pth has exactly OccDet-Net's keys, so full_pipeline.py, eval_shift.py,
diag_patch_stages.py and `occlusion_detector.py test` load it unchanged.
Validation (early stopping, threshold) uses the ORIGINAL generator's foliage only; held-out styles are never used to select anything.

HELD-OUT PROTOCOL (what makes 'unseen' true).  Painting styles: broad, maple, needle, grass.
  fold 1:  --styles needle grass   -> test on occ_foliage_broad, occ_foliage_maple      (never seen in training)
  fold 2:  --styles broad maple    -> test on occ_foliage_needle, occ_foliage_grass
Do not report a style as 'unseen' if it was in --styles.

ABLATION ARMS (same seed, same fold):
  A  recolour only      python train_occdet_robust.py train --paint-p 0 --recon-w 0 --cls-w 0 --out occ_detector_A
  B  + foliage painting python train_occdet_robust.py train --styles needle grass --recon-w 0 --cls-w 0 --out occ_detector_B1
  C  + clean head + cls python train_occdet_robust.py train --styles needle grass --out occ_detector_C1
"""
import argparse, os, sys, json, csv, time, random, hashlib
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import occlusion_detector as OD
import pipeline_utils as U
import make_foliage_testset as FT

PROTECTED = {"occ_detector_v2", "occ_detector_recolour"}


def recolour_u8(bgr, mask, shift):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); h = hsv[..., 0].astype(np.int16)
    h[mask] = (h[mask] + int(shift)) % 180
    hsv[..., 0] = h.astype(np.uint8)
    out = bgr.copy(); out[mask] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[mask]
    return out


class RobustNet(OD.OccDetNet):
    def __init__(self, in_ch=3, w=32):
        super().__init__(in_ch, w)
        cb = 16 * w
        self.rec = nn.Conv2d(w, 3, 1)                              # training only: clean crop
        self.cls = nn.Linear(2 * cb, len(U.CLASSES))               # training only: sign class

    def forward_train(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b), self.ag4(b, e4)], 1)); d3 = self.d3(torch.cat([self.u3(d4), self.ag3(d4, e3)], 1))
        d2 = self.d2(torch.cat([self.u2(d3), self.ag2(d3, e2)], 1)); d1 = self.d1(torch.cat([self.u1(d2), self.ag1(d2, e1)], 1))
        pooled = torch.cat([b.mean((2, 3)), b.amax((2, 3))], 1)
        cov = torch.sigmoid(self.cov(pooled)).squeeze(1)
        return self.seg(d1), cov, self.aux(d3), torch.sigmoid(self.rec(d1)), self.cls(pooled)

    def export_state(self):
        return {k: v for k, v in self.state_dict().items() if not (k.startswith("rec.") or k.startswith("cls."))}


class RobustDataset(Dataset):
    def __init__(self, rows, styles, paint_p, recolour_p):
        self.rows, self.styles, self.paint_p, self.recolour_p = rows, styles, paint_p, recolour_p

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; S = OD.SIZE
        rd = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_COLOR), S, interpolation=cv2.INTER_AREA)
        occ, clean = rd(r["occ_path"]), rd(r["clean_path"])
        m, box = OD.OccDataset._mask(r["mask_path"]), OD.OccDataset._mask(r["bbox_path"])
        ys, xs = np.where(box > 0)
        if len(xs) and np.random.rand() < self.paint_p and self.styles:
            lvl = r["_level"] if r["_level"] > 0 else np.random.randint(10, 81)
            frac = float(np.clip(lvl / 100.0 + np.random.uniform(-0.05, 0.05), 0.05, 0.85))
            img = clean.copy(); mk = np.zeros(S[::-1], bool)
            rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
            FT.foliage_on_box(img, mk, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), frac, self.styles[np.random.randint(len(self.styles))], rng)
            occ, m = img, mk.astype(np.float32)
        elif np.random.rand() < self.recolour_p:
            occ = recolour_u8(occ, m > 0, np.random.randint(20, 161))
        cov = float(m.sum() / max(1.0, box.sum()))
        img = cv2.cvtColor(occ, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        cl = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if np.random.rand() < 0.5:
            img, cl, m = img[:, ::-1].copy(), cl[:, ::-1].copy(), m[:, ::-1].copy()
        img = img * np.random.uniform(0.85, 1.15)
        if np.random.rand() < 0.3:
            img = img + np.random.normal(0, np.random.uniform(0.0, 0.02), img.shape).astype(np.float32)
        img = np.clip(img, 0, 1)
        cat = str(r.get("category", "")).strip().lower()
        k = U.CLASSES.index(cat) if cat in U.CLASSES else -1
        t = lambda a: torch.from_numpy(a.transpose(2, 0, 1).copy()).float()
        return t(img), torch.from_numpy(m).unsqueeze(0).float(), torch.tensor(min(cov, 1.0)).float(), t(cl), torch.tensor(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True); p = sub.add_parser("train")
    p.add_argument("--data-root", default="occ_dataset"); p.add_argument("--manifest", default=None)
    p.add_argument("--bs", type=int, default=16); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--out", default="occ_detector_robust")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=15); p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--styles", nargs="+", default=["needle", "grass"], choices=FT.STYLES)
    p.add_argument("--paint-p", type=float, default=0.5); p.add_argument("--recolour-p", type=float, default=0.5)
    p.add_argument("--recon-w", type=float, default=0.5); p.add_argument("--cls-w", type=float, default=0.2)
    a = ap.parse_args()
    if a.out.rstrip("/") in PROTECTED:
        raise SystemExit(f"refusing to write to {a.out}: choose another --out")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed); torch.backends.cudnn.benchmark = True
    DEV = OD.DEVICE
    manifest = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    split = OD.read_manifest(manifest, a.data_root, ("train", "val", "test"))
    ph = {q: {r["photo"] for r in split[q]} for q in split}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if ph[x] & ph[y]:
            raise RuntimeError(f"LEAKAGE: photos shared between {x} and {y}")
    train_rows, val_rows = OD.subsample(split["train"], a.limit), OD.subsample(split["val"], a.limit)
    del split["test"]
    print(f"train {len(train_rows)} | val {len(val_rows)} | painting styles {a.styles if a.paint_p > 0 else '-'} (p={a.paint_p}) | "
          f"recolour p={a.recolour_p} | recon-w {a.recon_w} cls-w {a.cls_w} | device {DEV}")
    os.makedirs(a.out, exist_ok=True)
    model = RobustNet(3, a.width).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=6, min_lr=1e-6)
    tl = DataLoader(RobustDataset(train_rows, a.styles, a.paint_p, a.recolour_p), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    drop_last=True, pin_memory=torch.cuda.is_available(), worker_init_fn=lambda _: cv2.setNumThreads(0))
    vl = OD.make_loader(val_rows, a.bs, False, False, a.workers)           # original generator foliage, original colours
    cfg = dict(vars(a), manifest_sha1=hashlib.sha1(open(manifest, "rb").read()).hexdigest(), torch=torch.__version__)
    json.dump(cfg, open(os.path.join(a.out, "run_config.json"), "w"), indent=2)
    best, best_ep, bad, hist, t0 = -1.0, 0, 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tr = 0.0; nb = 0
        for x, m, c, cl, k in tl:
            x, m, c, cl, k = x.to(DEV), m.to(DEV), c.to(DEV), cl.to(DEV), k.to(DEV)
            opt.zero_grad(set_to_none=True)
            seg, cov, aux, rec, cls = model.forward_train(x)
            loss, _ = OD.total_loss(seg, cov, aux, m, c)
            if a.recon_w > 0:
                loss = loss + a.recon_w * ((rec - cl).abs() * (1 + 2 * m)).mean()
            if a.cls_w > 0 and (k >= 0).any():
                loss = loss + a.cls_w * F.cross_entropy(cls, k, ignore_index=-1)
            if not torch.isfinite(loss):
                continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tr += loss.item(); nb += 1
        tr /= max(1, nb)
        model.eval(); vloss = 0.0; vn = 0
        with torch.no_grad():
            for x, m, c, _ in vl:
                x, m, c = x.to(DEV), m.to(DEV), c.to(DEV)
                seg, cov, aux = model(x, return_aux=True)
                l, _ = OD.total_loss(seg, cov, aux, m, c); vloss += l.item(); vn += 1
        stats, ch, cg = OD.predict_all(model, val_rows, a.bs, a.workers)
        dice = {t: float(stats[t]["dice"].mean()) for t in OD.THRESHOLDS}
        thr = max(dice, key=dice.get); vdice = dice[thr]
        sched.step(vdice)
        hist.append({"epoch": ep, "train_loss": tr, "val_loss": vloss / max(1, vn), "val_dice": vdice,
                     "val_iou": float(stats[thr]["iou"].mean()), "threshold": thr, "lr": opt.param_groups[0]["lr"]})
        print(f"  epoch {ep:03d}  train {tr:.4f}  val {vloss / max(1, vn):.4f}  Dice {vdice:.4f} (thr {thr})  IoU {hist[-1]['val_iou']:.4f}")
        if vdice > best:
            best, best_ep, bad = vdice, ep, 0
            torch.save({"model_state_dict": model.export_state(), "threshold": thr, "width": a.width, "epoch": ep,
                        "val_dice": vdice, "history": hist}, os.path.join(a.out, "best_occdet.pth"))
            print("    best model saved")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"  early stop at epoch {ep}"); break
    with open(os.path.join(a.out, "epoch_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)
    json.dump({"best_val_dice": best, "best_epoch": best_ep, "epochs_run": len(hist), "minutes": (time.time() - t0) / 60},
              open(os.path.join(a.out, "training_summary.json"), "w"), indent=2)
    print(f"\nbest val Dice {best:.4f} at epoch {best_ep} -> {a.out}/best_occdet.pth")


if __name__ == "__main__":
    main()
