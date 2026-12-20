"""
evaluate_test_v2.py
===================
Single test-set evaluation of the models trained by train_all_models_v2.py.
Run it ONCE, after all model choices are final.

What it reports (all on the crop TEST split, 256x256, values in [0,1]):
  full   : PSNR / SSIM over the whole crop                       (reconstruction vs clean)
  box    : PSNR / SSIM averaged over the sign box B               (mask = bbox_path)
  occ    : PSNR / MAE over the occluded sign pixels M_occ         (mask = mask_path)
  Baseline "occluded input" (no reconstruction) is reported with the same metrics.
Uncertainty: 95 % bootstrap CIs resampling PHOTOS (not crops), 2000 repetitions.
Paired differences between models (same test samples) with bootstrap CIs.
Breakdown per occlusion level.

Metric definitions (put these in the paper):
  PSNR_R = 10 log10( 1 / MSE_R ),  MSE_R = mean over pixels in R and over RGB channels of (pred - clean)^2
  SSIM_R = mean over pixels in R of the Gaussian-window SSIM map (11x11, sigma 1.5, C1=0.01^2, C2=0.03^2,
           averaged over RGB channels); the window is computed on the whole crop, then averaged inside R.
  MAE_occ = mean |pred - clean| over M_occ pixels and RGB channels.

Input at test time: the GROUND-TRUTH occlusion mask M_occ (oracle) and its 15x15 dilation as the "box" channel,
exactly as in training (bbox-mode dilated). Results therefore describe reconstruction given a known mask;
they are NOT end-to-end numbers. An estimated mask must be evaluated separately.

Usage:
    python evaluate_test_v2.py                      # all models found in *_v2 folders
    python evaluate_test_v2.py --only A E
    python evaluate_test_v2.py --ref E              # paired differences are reference minus other
"""
import os, re, sys, json, csv, argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import train_all_models_v2 as T      # same architectures, dataset code and constants as training

N_BOOT = 2000
KEYS = ["psnr_full", "ssim_full", "psnr_box", "ssim_box", "psnr_occ", "mae_occ"]


# ------------------------------------------------------------------ data
def load_test(manifest, data_root):
    with open(manifest) as f:
        split = json.load(f)
    rows = split["test"]
    if not rows:
        raise RuntimeError("manifest has no test samples")
    out = []
    for r in rows:
        r = dict(r)
        for k in ("clean_path", "occ_path", "mask_path", "visible_path", "bbox_path"):
            if k in r:
                r[k] = os.path.join(data_root, r[k])
        m = re.search(r"occluded[/\\](\d+)[/\\]", r["occ_path"])
        r["_level"] = int(r.get("occ_level", r.get("level", m.group(1) if m else -1)))
        out.append(r)
    return out


class TestSet(Dataset):
    """Wraps training SignDataset (so the network input is built identically) and adds the box mask,
    the baseline (occluded image) and the sample index."""
    def __init__(self, rows, in_ch):
        self.rows = rows
        self.base = T.SignDataset(rows, T.TARGET_SIZE, in_ch=in_ch, augment=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y, occ = self.base[i]
        box = self.base._load_mask(self.rows[i]["bbox_path"])
        return x, y, occ, torch.from_numpy(box).unsqueeze(0).float(), i


# ------------------------------------------------------------------ metrics
def ssim_map(x, y, ws=11, sigma=1.5):
    x = x.clamp(0, 1); y = y.clamp(0, 1)
    C = x.shape[1]
    win = T._gauss_win(ws, sigma, C, x.device)
    pad = ws // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=C)
    mu_y = F.conv2d(y, win, padding=pad, groups=C)
    sx = (F.conv2d(x * x, win, padding=pad, groups=C) - mu_x ** 2).clamp(min=0)
    sy = (F.conv2d(y * y, win, padding=pad, groups=C) - mu_y ** 2).clamp(min=0)
    sxy = F.conv2d(x * y, win, padding=pad, groups=C) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2))
    return m.mean(1, keepdim=True)                       # B,1,H,W


def masked_mean(v, mask):
    """v: B,C,H,W or B,1,H,W ; mask: B,1,H,W (0/1). -> B (nan where mask empty)"""
    v = v.mean(1, keepdim=True) if v.shape[1] > 1 else v
    num = (v * mask).sum((1, 2, 3))
    den = mask.sum((1, 2, 3))
    out = num / den.clamp(min=1)
    out[den == 0] = float("nan")
    return out


def psnr_from_mse(mse):
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-10))


def batch_metrics(pred, clean, occ, box):
    pred = pred.clamp(0, 1)
    sq = (pred - clean) ** 2
    full = torch.ones_like(occ)
    smap = ssim_map(pred, clean)
    return {
        "psnr_full": psnr_from_mse(masked_mean(sq, full)),
        "ssim_full": masked_mean(smap, full),
        "psnr_box": psnr_from_mse(masked_mean(sq, box)),
        "ssim_box": masked_mean(smap, box),
        "psnr_occ": psnr_from_mse(masked_mean(sq, occ)),
        "mae_occ": masked_mean((pred - clean).abs(), occ),
    }


# ------------------------------------------------------------------ bootstrap over photos
def photo_index(photos):
    names = sorted(set(photos))
    lut = {p: i for i, p in enumerate(names)}
    return np.array([lut[p] for p in photos]), len(names)


def boot_ci(v, pid, P, rng, R=N_BOOT):
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    sums = np.bincount(pid[ok], weights=v[ok], minlength=P)
    cnt = np.bincount(pid[ok], minlength=P).astype(float)
    mean = v[ok].mean() if ok.any() else float("nan")
    keep = np.where(cnt > 0)[0]
    if len(keep) == 0:
        return mean, float("nan"), float("nan")
    ids = rng.integers(0, len(keep), size=(R, len(keep)))
    s = sums[keep][ids].sum(1)
    c = cnt[keep][ids].sum(1)
    bm = s / c
    return mean, float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# ------------------------------------------------------------------ model loading / inference
def load_model(cfg, ckpt_path):
    if cfg["arch"] == "advanced":
        m = T.AdvancedUNet(in_ch=cfg["in_ch"], out_ch=3)
    else:
        m = T.UNet(in_ch=cfg["in_ch"], out_ch=3)
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(ck["model_state_dict"])
    return m.to(T.DEVICE).eval(), int(ck.get("epoch", -1))


@torch.no_grad()
def run_model(model, rows, in_ch, bs, baseline=False):
    ds = TestSet(rows, in_ch)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    res = {k: np.full(len(rows), np.nan) for k in KEYS}
    for x, y, occ, box, idx in dl:
        x, y, occ, box = x.to(T.DEVICE), y.to(T.DEVICE), occ.to(T.DEVICE), box.to(T.DEVICE)
        pred = x[:, :3] if baseline else model(x)
        mt = batch_metrics(pred, y, occ, box)
        for k in KEYS:
            res[k][idx.numpy()] = mt[k].cpu().numpy()
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="occ_dataset")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--suffix", default="_v2")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--ref", default="E", help="model letter used as reference for paired differences")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="eval_test_v2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    T.BBOX_MODE = "dilated"
    manifest = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    rows = load_test(manifest, a.data_root)
    photos = [r["photo"] for r in rows]
    pid, P = photo_index(photos)
    levels = np.array([r["_level"] for r in rows])
    print(f"test samples: {len(rows)} | photos: {P} | levels: {sorted(set(levels.tolist()))}")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    results, epochs = {}, {}
    # baseline: no reconstruction
    results["Occluded input"] = run_model(None, rows, 3, a.bs, baseline=True)
    for cfg in T.MODELS:
        letter = cfg["name"].split("_")[1]
        if a.only and letter not in a.only:
            continue
        ck = os.path.join(cfg["save_dir"] + a.suffix, cfg["ckpt"])
        if not os.path.exists(ck):
            print(f"skip {cfg['name']}: {ck} not found"); continue
        model, ep = load_model(cfg, ck)
        print(f"evaluating {cfg['name']} (checkpoint epoch {ep})")
        results[cfg["name"]] = run_model(model, rows, cfg["in_ch"], a.bs)
        epochs[cfg["name"]] = ep
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # per-sample csv
    for name, r in results.items():
        with open(os.path.join(a.out, f"per_sample_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "photo", "level"] + KEYS)
            for i, row in enumerate(rows):
                w.writerow([row.get("image_id", i), row["photo"], row["_level"]] + [f"{r[k][i]:.6f}" for k in KEYS])

    # summaries with bootstrap CIs
    summary = {"n_samples": len(rows), "n_photos": P, "bootstrap": f"{N_BOOT} resamples of photos",
               "checkpoint_epochs": epochs, "overall": {}, "per_level": {}, "paired_vs_ref": {}}
    for name, r in results.items():
        summary["overall"][name] = {k: dict(zip(("mean", "lo", "hi"), boot_ci(r[k], pid, P, rng))) for k in KEYS}
        for L in sorted(set(levels.tolist())):
            sel = levels == L
            p2, P2 = photo_index([p for p, s in zip(photos, sel) if s])
            summary["per_level"].setdefault(name, {})[str(L)] = {
                k: dict(zip(("mean", "lo", "hi"), boot_ci(r[k][sel], p2, P2, rng))) for k in ("psnr_box", "ssim_box", "psnr_occ")}
    ref = next((n for n in results if n.split("_")[1:2] == [a.ref]), None)
    if ref:
        for name, r in results.items():
            if name == ref:
                continue
            summary["paired_vs_ref"][f"{ref} - {name}"] = {
                k: dict(zip(("mean", "lo", "hi"), boot_ci(results[ref][k] - r[k], pid, P, rng)))
                for k in ("psnr_box", "ssim_box", "psnr_occ", "mae_occ")}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # print table
    print("\nOVERALL (mean [95% CI over photos])")
    hdr = f"{'model':<26}{'PSNR_box':>20}{'SSIM_box':>22}{'PSNR_occ':>20}{'MAE_occ':>22}"
    print(hdr); print("-" * len(hdr))
    for name in results:
        s = summary["overall"][name]
        f_ = lambda k, d: f"{s[k]['mean']:.{d}f} [{s[k]['lo']:.{d}f},{s[k]['hi']:.{d}f}]"
        print(f"{name:<26}{f_('psnr_box',2):>20}{f_('ssim_box',3):>22}{f_('psnr_occ',2):>20}{f_('mae_occ',4):>22}")
    if ref:
        print(f"\nPAIRED DIFFERENCE ({ref} minus other; CI excluding 0 = reliable difference)")
        for k, v in summary["paired_vs_ref"].items():
            print(f"  {k:<40}" + "  ".join(f"{m} {x['mean']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]" for m, x in v.items()))
    print(f"\nsaved to {a.out}/ (summary.json, per_sample_*.csv)")


if __name__ == "__main__":
    main()
