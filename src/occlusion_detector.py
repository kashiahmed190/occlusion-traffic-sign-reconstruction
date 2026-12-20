"""
occlusion_detector.py
=====================
OccDet-Net: a multi-task occlusion detector for road-sign crops.

Given ONLY the occluded sign crop (no mask, no box), it predicts
  1. a pixel mask of the occluded part of the sign (segmentation head), and
  2. the occlusion level, i.e. the share of the sign covered (regression head, 0..1).

It replaces the ground-truth mask that the reconstruction models (B to E) received at test time, and so
answers the reviewer's point that ground-truth masks must not be needed at inference.

Architecture (9.82 M parameters, 256x256 input)
  residual encoder (32-64-128-256) -> ASPP bottleneck (rates 1/2/4 + global pooling, sized for the 16x16 map)
  -> attention-gated decoder -> segmentation head (256x256), auxiliary segmentation head (64x64)
  coverage head on the bottleneck (global average + global max pooling -> MLP -> sigmoid)

Loss
  L = [BCE + soft Dice](mask) + 0.3 [BCE + soft Dice](aux mask, 64x64) + 0.5 SmoothL1(coverage)

Protocol (same as train_all_models_v2.py)
  * data: occ_dataset/manifest_crops.json, photo-level split
  * train on TRAIN; LR schedule, early stopping, checkpoint and mask threshold are chosen on VAL only
  * the TEST split is read only by the `test` and `pipeline` commands

Commands
  python occlusion_detector.py train                      # train, writes occ_detector_v2/
  python occlusion_detector.py train --epochs 1 --limit 64   # quick smoke test
  python occlusion_detector.py test                       # mask / coverage metrics on TEST (+ latency, figure)
  python occlusion_detector.py pipeline --models A E      # reconstruction with oracle mask vs PREDICTED mask vs no mask
"""
import os, re, sys, json, csv, time, argparse, random, hashlib
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE = (256, 256)
THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 0.701, 0.05)]
N_BOOT = 2000


# ===================================================================== model
class ResBlock(nn.Module):
    """Residual double-conv block (same definition as ResConvBlock in Model E)."""
    def __init__(self, cin, cout, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.proj = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        r = self.proj(x)
        x = F.relu(self.b1(self.c1(x)), inplace=True)
        x = F.relu(self.b2(self.c2(x)), inplace=True)
        return self.drop(F.relu(x + r, inplace=True))


class AttentionGate(nn.Module):
    def __init__(self, fg, fx, fint):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(fg, fint, 1, bias=False), nn.BatchNorm2d(fint))
        self.wx = nn.Sequential(nn.Conv2d(fx, fint, 1, bias=False), nn.BatchNorm2d(fint))
        self.psi = nn.Sequential(nn.Conv2d(fint, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))


class ASPP(nn.Module):
    """ASPP with configurable dilation rates (defaults suit a 16x16 bottleneck)."""
    def __init__(self, cin, cout, rates=(1, 2, 4)):
        super().__init__()
        def br(k, d):
            return nn.Sequential(nn.Conv2d(cin, cout, k, padding=0 if k == 1 else d, dilation=d, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.b0 = br(1, 1)
        self.bs = nn.ModuleList([br(3, r) for r in rates])
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False),
                                nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        n = 2 + len(rates)
        self.proj = nn.Sequential(nn.Conv2d(cout * n, cout, 1, bias=False), nn.BatchNorm2d(cout),
                                  nn.ReLU(inplace=True), nn.Dropout2d(0.3))

    def forward(self, x):
        h, w = x.shape[-2:]
        g = F.interpolate(self.gp(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([self.b0(x)] + [b(x) for b in self.bs] + [g], 1))


class OccDetNet(nn.Module):
    def __init__(self, in_ch=3, w=32, rates=(1, 2, 4)):
        super().__init__()
        c1, c2, c3, c4, cb = w, 2 * w, 4 * w, 8 * w, 16 * w          # 32 64 128 256 512
        self.e1 = ResBlock(in_ch, c1, 0.1); self.e2 = ResBlock(c1, c2, 0.1)
        self.e3 = ResBlock(c2, c3, 0.2);    self.e4 = ResBlock(c3, c4, 0.2)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ASPP(c4, cb, rates)
        self.ag4 = AttentionGate(cb, c4, c4 // 2); self.ag3 = AttentionGate(c4, c3, c3 // 2)
        self.ag2 = AttentionGate(c3, c2, c2 // 2); self.ag1 = AttentionGate(c2, c1, c1 // 2)
        self.u4 = nn.ConvTranspose2d(cb, c4, 2, stride=2); self.d4 = ResBlock(2 * c4, c4, 0.2)
        self.u3 = nn.ConvTranspose2d(c4, c3, 2, stride=2); self.d3 = ResBlock(2 * c3, c3, 0.2)
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2); self.d2 = ResBlock(2 * c2, c2, 0.1)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2); self.d1 = ResBlock(2 * c1, c1, 0.1)
        self.seg = nn.Conv2d(c1, 1, 1)                  # logits at 256x256
        self.aux = nn.Conv2d(c3, 1, 1)                  # logits at 64x64 (training only)
        self.cov = nn.Sequential(nn.Linear(2 * cb, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x, return_aux=False):
        e1 = self.e1(x);              e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2));  e4 = self.e4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b),  self.ag4(b,  e4)], 1))
        d3 = self.d3(torch.cat([self.u3(d4), self.ag3(d4, e3)], 1))
        d2 = self.d2(torch.cat([self.u2(d3), self.ag2(d3, e2)], 1))
        d1 = self.d1(torch.cat([self.u1(d2), self.ag1(d2, e1)], 1))
        seg = self.seg(d1)
        cov = torch.sigmoid(self.cov(torch.cat([b.mean((2, 3)), b.amax((2, 3))], 1))).squeeze(1)
        if return_aux:
            return seg, cov, self.aux(d3)
        return seg, cov


# ===================================================================== data
def read_manifest(path, data_root, parts):
    with open(path) as f:
        split = json.load(f)
    out = {}
    for p in parts:
        rows = []
        for r in split[p]:
            r = dict(r)
            for k in ("clean_path", "occ_path", "mask_path", "visible_path", "bbox_path"):
                if k in r:
                    r[k] = os.path.join(data_root, r[k])
            m = re.search(r"occluded[/\\](\d+)[/\\]", r["occ_path"])
            r["_level"] = int(r.get("occ_level", r.get("level", m.group(1) if m else -1)))
            rows.append(r)
        out[p] = rows
    return out


def subsample(rows, limit):
    if not limit or limit >= len(rows):
        return rows
    step = max(1, len(rows) // limit)
    return rows[::step][:limit]


class OccDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _mask(path):
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Cannot read mask: {path}")
        return (cv2.resize(m, SIZE, interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(r["occ_path"], cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read: {r['occ_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m, box = self._mask(r["mask_path"]), self._mask(r["bbox_path"])
        cov = float(m.sum() / max(1.0, box.sum()))                     # share of the sign box that is occluded
        if self.augment:
            if np.random.rand() < 0.5:                                  # horizontal flip only
                img, m = img[:, ::-1].copy(), m[:, ::-1].copy()
            img = img * np.random.uniform(0.85, 1.15)
            if np.random.rand() < 0.3:
                img = img + np.random.normal(0, np.random.uniform(0.0, 0.02), img.shape).astype(np.float32)
            img = np.clip(img, 0, 1)
        x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
        return x, torch.from_numpy(m).unsqueeze(0).float(), torch.tensor(min(cov, 1.0)).float(), i


def make_loader(rows, bs, shuffle, augment, workers):
    return DataLoader(OccDataset(rows, augment), batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle,
                      worker_init_fn=lambda _: cv2.setNumThreads(0))


# ===================================================================== losses and metrics
def dice_loss(logit, gt):
    p = torch.sigmoid(logit)
    num = 2 * (p * gt).sum((1, 2, 3)) + 1.0
    den = p.sum((1, 2, 3)) + gt.sum((1, 2, 3)) + 1.0
    return (1 - num / den).mean()


def seg_loss(logit, gt):
    return F.binary_cross_entropy_with_logits(logit, gt) + dice_loss(logit, gt)


def total_loss(seg, cov, aux, gt, cov_gt):
    gt_aux = F.adaptive_max_pool2d(gt, aux.shape[-2:])               # 64x64 target: pixel is 1 if any source pixel is 1
    l_seg = seg_loss(seg, gt)
    l_aux = seg_loss(aux, gt_aux)
    l_cov = F.smooth_l1_loss(cov, cov_gt)
    return l_seg + 0.3 * l_aux + 0.5 * l_cov, (l_seg.item(), l_aux.item(), l_cov.item())


def seg_stats(prob, gt, thr):
    pred = (prob > thr).float()
    tp = (pred * gt).sum((1, 2, 3)); fp = (pred * (1 - gt)).sum((1, 2, 3)); fn = ((1 - pred) * gt).sum((1, 2, 3))
    return {"dice": (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6),
            "iou": (tp + 1e-6) / (tp + fp + fn + 1e-6),
            "precision": tp / (tp + fp).clamp(min=1), "recall": tp / (tp + fn).clamp(min=1),
            "area_err": (pred.mean((1, 2, 3)) - gt.mean((1, 2, 3))).abs()}


def photo_index(photos):
    names = sorted(set(photos)); lut = {p: i for i, p in enumerate(names)}
    return np.array([lut[p] for p in photos]), len(names)


def boot_ci(v, pid, P, rng, R=N_BOOT):
    v = np.asarray(v, float); ok = ~np.isnan(v)
    sums = np.bincount(pid[ok], weights=v[ok], minlength=P); cnt = np.bincount(pid[ok], minlength=P).astype(float)
    keep = np.where(cnt > 0)[0]
    ids = rng.integers(0, len(keep), size=(R, len(keep)))
    bm = sums[keep][ids].sum(1) / cnt[keep][ids].sum(1)
    return float(v[ok].mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# ===================================================================== inference helpers
@torch.no_grad()
def predict_all(model, rows, bs, workers):
    """Returns dict of numpy arrays aligned with rows: prob maps are NOT stored; per-threshold stats are."""
    dl = make_loader(rows, bs, False, False, workers)
    model.eval()
    n = len(rows)
    stats = {t: {k: np.zeros(n) for k in ("dice", "iou", "precision", "recall", "area_err")} for t in THRESHOLDS}
    cov_hat, cov_gt = np.zeros(n), np.zeros(n)
    for x, m, c, idx in dl:
        x, m = x.to(DEVICE), m.to(DEVICE)
        logit, cov = model(x)
        prob = torch.sigmoid(logit)
        idx = idx.numpy()
        for t in THRESHOLDS:
            s = seg_stats(prob, m, t)
            for k, v in s.items():
                stats[t][k][idx] = v.cpu().numpy()
        cov_hat[idx] = cov.cpu().numpy(); cov_gt[idx] = c.numpy()
    return stats, cov_hat, cov_gt


def load_detector(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location="cpu")
    m = OccDetNet(in_ch=3, w=ck.get("width", 32)); m.load_state_dict(ck["model_state_dict"])
    return m.to(DEVICE).eval(), float(ck.get("threshold", 0.5)), ck


# ===================================================================== train
def cmd_train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed); torch.backends.cudnn.benchmark = True
    manifest = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    split = read_manifest(manifest, a.data_root, ("train", "val", "test"))
    ph = {p: {r["photo"] for r in split[p]} for p in split}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if ph[x] & ph[y]:
            raise RuntimeError(f"LEAKAGE: photos shared between {x} and {y}")
    train_rows, val_rows = subsample(split["train"], a.limit), subsample(split["val"], a.limit)
    del split["test"]                                         # the test split is not used in training
    print(f"train {len(train_rows)} samples | val {len(val_rows)} samples | device {DEVICE}")
    os.makedirs(a.out, exist_ok=True)
    model = OccDetNet(3, a.width).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"OccDet-Net parameters: {n_par:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=6, min_lr=1e-6)
    tl, vl = make_loader(train_rows, a.bs, True, True, a.workers), make_loader(val_rows, a.bs, False, False, a.workers)
    cfg = dict(vars(a), manifest_sha1=hashlib.sha1(open(manifest, "rb").read()).hexdigest(), parameters=n_par,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    json.dump(cfg, open(os.path.join(a.out, "run_config.json"), "w"), indent=2)
    best, best_ep, bad, hist, t0 = -1.0, 0, 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tr = 0.0; nb = 0
        for x, m, c, _ in tl:
            x, m, c = x.to(DEVICE), m.to(DEVICE), c.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            seg, cov, aux = model(x, return_aux=True)
            loss, _ = total_loss(seg, cov, aux, m, c)
            if not torch.isfinite(loss):
                continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tr += loss.item(); nb += 1
        tr /= max(1, nb)
        model.eval(); vloss = 0.0; vn = 0
        with torch.no_grad():
            for x, m, c, _ in vl:
                x, m, c = x.to(DEVICE), m.to(DEVICE), c.to(DEVICE)
                seg, cov, aux = model(x, return_aux=True)
                l, _ = total_loss(seg, cov, aux, m, c); vloss += l.item(); vn += 1
        stats, ch, cg = predict_all(model, val_rows, a.bs, a.workers)
        dice = {t: float(stats[t]["dice"].mean()) for t in THRESHOLDS}
        thr = max(dice, key=dice.get); vdice = dice[thr]
        cmae = float(np.abs(ch - cg).mean() * 100)
        sched.step(vdice)
        hist.append({"epoch": ep, "train_loss": tr, "val_loss": vloss / max(1, vn), "val_dice": vdice,
                     "val_iou": float(stats[thr]["iou"].mean()), "threshold": thr, "val_cov_mae_pts": cmae,
                     "lr": opt.param_groups[0]["lr"]})
        print(f"  epoch {ep:03d}  train {tr:.4f}  val {vloss / max(1, vn):.4f}  Dice {vdice:.4f} (thr {thr})  "
              f"IoU {hist[-1]['val_iou']:.4f}  cov MAE {cmae:.2f} pts  lr {opt.param_groups[0]['lr']:.1e}")
        if vdice > best:
            best, best_ep, bad = vdice, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "threshold": thr, "width": a.width, "epoch": ep,
                        "val_dice": vdice, "history": hist}, os.path.join(a.out, "best_occdet.pth"))
            print("    best model saved")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"  early stop at epoch {ep}"); break
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=2)
    with open(os.path.join(a.out, "epoch_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)
    json.dump({"best_val_dice": best, "best_epoch": best_ep, "epochs_run": len(hist), "minutes": (time.time() - t0) / 60,
               "parameters": n_par}, open(os.path.join(a.out, "training_summary.json"), "w"), indent=2)
    print(f"\nbest val Dice {best:.4f} at epoch {best_ep}  ->  {a.out}/best_occdet.pth\n"
          f"Next: python occlusion_detector.py test")


# ===================================================================== test
def latency(model, n=200):
    x = torch.rand(1, 3, *SIZE, device=DEVICE); ts = []
    with torch.no_grad():
        for i in range(n + 20):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter(); model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            if i >= 20:
                ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


@torch.no_grad()
def save_figure(model, rows, thr, path, n=12):
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, n).astype(int)]
    ds = OccDataset(pick); lines = []
    for i in range(len(pick)):
        x, m, c, _ = ds[i]
        logit, cov = model(x.unsqueeze(0).to(DEVICE))
        p = (torch.sigmoid(logit)[0, 0] > thr).cpu().numpy().astype(np.uint8); g = m[0].numpy().astype(np.uint8)
        img = (x.numpy().transpose(1, 2, 0)[:, :, ::-1] * 255).astype(np.uint8)
        err = np.zeros((*g.shape, 3), np.uint8)
        err[(p == 1) & (g == 1)] = (255, 255, 255); err[(p == 1) & (g == 0)] = (0, 0, 255); err[(p == 0) & (g == 1)] = (255, 0, 0)
        gt3, pr3 = [cv2.cvtColor(v * 255, cv2.COLOR_GRAY2BGR) for v in (g, p)]
        row = np.hstack([img, gt3, pr3, err])
        cv2.putText(row, f"L{pick[i]['_level']}  cov {c.item()*100:.0f}% -> {cov.item()*100:.0f}%", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        lines.append(cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cols = [np.vstack(lines[i::2]) for i in range(2)]
    cv2.imwrite(path, np.hstack(cols))


def cmd_test(a):
    model, thr, ck = load_detector(a.ckpt)
    manifest = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    rows = subsample(read_manifest(manifest, a.data_root, ("test",))["test"], a.limit)
    pid, P = photo_index([r["photo"] for r in rows]); levels = np.array([r["_level"] for r in rows])
    print(f"test samples {len(rows)} | photos {P} | threshold (chosen on val) {thr} | checkpoint epoch {ck.get('epoch')}")
    stats, ch, cg = predict_all(model, rows, a.bs, a.workers)
    s = stats[thr]; rng = np.random.default_rng(0); os.makedirs(a.out, exist_ok=True)
    out = {"n_samples": len(rows), "n_photos": P, "threshold": thr, "overall": {}, "per_level": {}}
    for k in ("dice", "iou", "precision", "recall", "area_err"):
        out["overall"][k] = dict(zip(("mean", "lo", "hi"), boot_ci(s[k], pid, P, rng)))
    err = np.abs(ch - cg) * 100
    out["overall"]["coverage_mae_pts"] = dict(zip(("mean", "lo", "hi"), boot_ci(err, pid, P, rng)))
    out["overall"]["coverage_within_10_pts"] = dict(zip(("mean", "lo", "hi"), boot_ci((err <= 10).astype(float), pid, P, rng)))
    out["overall"]["coverage_pearson_r"] = float(np.corrcoef(ch, cg)[0, 1])
    for L in sorted(set(levels.tolist())):
        sel = levels == L; p2, P2 = photo_index([r["photo"] for r, k in zip(rows, sel) if k])
        out["per_level"][str(L)] = {k: dict(zip(("mean", "lo", "hi"), boot_ci(s[k][sel], p2, P2, rng))) for k in ("dice", "iou")}
        out["per_level"][str(L)]["coverage_mae_pts"] = float(err[sel].mean())
    out["latency_ms_batch1"] = dict(zip(("median", "p95"), latency(model)))
    out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out["parameters"] = sum(p.numel() for p in model.parameters())
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    with open(os.path.join(a.out, "per_sample.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image_id", "photo", "level", "dice", "iou", "precision", "recall", "cov_gt", "cov_pred"])
        for i, r in enumerate(rows):
            w.writerow([r.get("image_id", i), r["photo"], r["_level"]] + [f"{s[k][i]:.5f}" for k in ("dice", "iou", "precision", "recall")]
                       + [f"{cg[i]:.4f}", f"{ch[i]:.4f}"])
    save_figure(model, rows, thr, os.path.join(a.out, "qualitative.png"))
    f_ = lambda d, n=3: f"{d['mean']:.{n}f} [{d['lo']:.{n}f}, {d['hi']:.{n}f}]"
    o = out["overall"]
    print("\nMASK  (mean [95% CI over photos])")
    print(f"  Dice {f_(o['dice'])}   IoU {f_(o['iou'])}   precision {f_(o['precision'])}   recall {f_(o['recall'])}")
    print(f"  area error (share of crop) {f_(o['area_err'], 4)}")
    print("COVERAGE (share of the sign covered)")
    print(f"  MAE {f_(o['coverage_mae_pts'], 2)} points   within 10 points {f_(o['coverage_within_10_pts'])}   Pearson r {o['coverage_pearson_r']:.3f}")
    print("PER LEVEL     " + "  ".join(f"{L}%: Dice {v['dice']['mean']:.3f} / cov MAE {v['coverage_mae_pts']:.1f}" for L, v in out["per_level"].items()))
    print(f"LATENCY  batch 1, {out['device']}: median {out['latency_ms_batch1']['median']:.2f} ms, p95 {out['latency_ms_batch1']['p95']:.2f} ms")
    print(f"\nsaved to {a.out}/ (summary.json, per_sample.csv, qualitative.png)")


# ===================================================================== pipeline: detector -> reconstruction
@torch.no_grad()
def cmd_pipeline(a):
    import evaluate_test_v2 as EV                 # same metrics, models and test rows as the reconstruction evaluation
    T = EV.T
    det, thr, ck = load_detector(a.ckpt)
    manifest = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    rows = subsample(EV.load_test(manifest, a.data_root), a.limit)
    pid, P = EV.photo_index([r["photo"] for r in rows]); rng = np.random.default_rng(0)
    print(f"test samples {len(rows)} | photos {P} | detector threshold {thr}")
    recon = {}
    for cfg in T.MODELS:
        letter = cfg["name"].split("_")[1]
        if letter in a.models:
            m, ep = EV.load_model(cfg, os.path.join(cfg["save_dir"] + a.suffix, cfg["ckpt"])); recon[letter] = (cfg, m)
            print(f"loaded {cfg['name']} (epoch {ep})")
    conds = {"Occluded input": None}
    for L, (cfg, _) in recon.items():
        if cfg["in_ch"] == 3:
            conds[f"{L}: no mask"] = None
        else:
            conds[f"{L}: oracle mask"] = None; conds[f"{L}: predicted mask"] = None
    res = {k: {m: np.full(len(rows), np.nan) for m in EV.KEYS} for k in conds}
    dl = DataLoader(EV.TestSet(rows, 3), batch_size=a.bs, shuffle=False, num_workers=0)

    def put(name, pred, y, occ, box, idx):
        mt = EV.batch_metrics(pred, y, occ, box)
        for k in EV.KEYS:
            res[name][k][idx.numpy()] = mt[k].cpu().numpy()

    for x, y, occ, box, idx in (tuple(t.to(T.DEVICE) if torch.is_tensor(t) and i < 4 else t for i, t in enumerate(b)) for b in dl):
        logit, _ = det(x)
        mp = (torch.sigmoid(logit) > thr).float()
        put("Occluded input", x, y, occ, box, idx)
        for L, (cfg, m) in recon.items():
            dil = lambda z: F.max_pool2d(z, 15, 1, 7)                    # = 15x15 dilation used in training
            if cfg["in_ch"] == 3:
                put(f"{L}: no mask", m(x), y, occ, box, idx)
            else:
                put(f"{L}: oracle mask", m(torch.cat([x, occ, dil(occ)], 1)), y, occ, box, idx)
                put(f"{L}: predicted mask", m(torch.cat([x, mp, dil(mp)], 1)), y, occ, box, idx)
    summ = {"n_samples": len(rows), "n_photos": P, "detector_threshold": thr, "overall": {}, "paired": {}}
    for k, r in res.items():
        summ["overall"][k] = {m: dict(zip(("mean", "lo", "hi"), EV.boot_ci(r[m], pid, P, rng))) for m in EV.KEYS}
    for L, (cfg, _) in recon.items():
        if cfg["in_ch"] != 3:
            summ["paired"][f"{L}: oracle - predicted"] = {m: dict(zip(("mean", "lo", "hi"), EV.boot_ci(
                res[f"{L}: oracle mask"][m] - res[f"{L}: predicted mask"][m], pid, P, rng))) for m in ("psnr_box", "ssim_box", "psnr_occ")}
            if "A" in recon and recon["A"][0]["in_ch"] == 3:
                summ["paired"][f"{L}: predicted - A (no mask)"] = {m: dict(zip(("mean", "lo", "hi"), EV.boot_ci(
                    res[f"{L}: predicted mask"][m] - res["A: no mask"][m], pid, P, rng))) for m in ("psnr_box", "ssim_box", "psnr_occ")}
    os.makedirs(a.out, exist_ok=True)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    for k, r in res.items():
        with open(os.path.join(a.out, f"per_sample_{k.replace(': ', '_').replace(' ', '_')}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image_id", "photo", "level"] + EV.KEYS)
            for i, row in enumerate(rows):
                w.writerow([row.get("image_id", i), row["photo"], row["_level"]] + [f"{r[m][i]:.6f}" for m in EV.KEYS])
    print("\nRECONSTRUCTION AFTER DETECTION (mean [95% CI over photos])")
    hdr = f"{'condition':<26}{'PSNR_box':>22}{'SSIM_box':>24}{'PSNR_occ':>22}"
    print(hdr); print("-" * len(hdr))
    for k in res:
        s = summ["overall"][k]; f_ = lambda m, d: f"{s[m]['mean']:.{d}f} [{s[m]['lo']:.{d}f},{s[m]['hi']:.{d}f}]"
        print(f"{k:<26}{f_('psnr_box', 2):>22}{f_('ssim_box', 3):>24}{f_('psnr_occ', 2):>22}")
    for k, v in summ["paired"].items():
        print(f"  {k:<30}" + "  ".join(f"{m} {x['mean']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]" for m, x in v.items()))
    print(f"\nsaved to {a.out}/")


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--data-root", default="occ_dataset"); p.add_argument("--manifest", default=None)
        p.add_argument("--bs", type=int, default=16); p.add_argument("--workers", type=int, default=4)
        p.add_argument("--limit", type=int, default=0, help="use at most N samples per split (smoke test)")
    t = sub.add_parser("train"); common(t)
    t.add_argument("--out", default="occ_detector_v2"); t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--patience", type=int, default=15)
    t.add_argument("--width", type=int, default=32); t.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("test"); common(s)
    s.add_argument("--ckpt", default="occ_detector_v2/best_occdet.pth"); s.add_argument("--out", default="eval_occdet_v2")
    q = sub.add_parser("pipeline"); common(q)
    q.add_argument("--ckpt", default="occ_detector_v2/best_occdet.pth"); q.add_argument("--out", default="eval_pipeline_v2")
    q.add_argument("--models", nargs="+", default=["A", "E"]); q.add_argument("--suffix", default="_v2")
    a = ap.parse_args()
    {"train": cmd_train, "test": cmd_test, "pipeline": cmd_pipeline}[a.cmd](a)


if __name__ == "__main__":
    main()
