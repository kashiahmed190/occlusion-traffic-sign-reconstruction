#!/usr/bin/env python
"""
train_modelE_foliage.py
=======================
Re-trains Model E (inpainting) with VARIED FOLIAGE, using train_all_models_v2.py exactly as it is (imported, not modified):
same architecture, same loss (loss_E), same optimiser, schedule, early stopping, split. Only the training DATA changes:

  * with probability --paint-p the occluded input is REBUILT: the CLEAN crop (the training target) is repainted with
    procedurally drawn foliage of a random style from --styles (make_foliage_testset.py) at the sample's level; the exact
    mask, its 15x15 dilation and the loss mask all come from the painting
  * with probability --noisy-mask-p the mask CHANNELS given to the network (not the loss mask) are perturbed - eroded or
    dilated by 1-3 px, or with a few blobs dropped - to resemble a predicted mask (the pipeline never sees the exact one)
  * validation (checkpoint selection, early stopping) uses the original generator's foliage only

It writes into <save_dir><suffix> (default suffix _fol) and refuses _v2 / _s43 / _s44, so the paper's Model E is never overwritten.
Use it in the pipeline with:  --suffix _fol      (full_pipeline.py / diag_patch_stages.py)

HELD-OUT PROTOCOL: --styles needle grass  -> test on occ_foliage_broad and occ_foliage_maple (never seen in training).

  python train_modelE_foliage.py --styles needle grass --suffix _fol
"""
import argparse, os, re, sys
import numpy as np, cv2, torch
import train_all_models_v2 as T
import make_foliage_testset as FT

PROTECTED_SUFFIX = {"_v2", "_s43", "_s44", ""}
CFG = {}
_CHECKED = {"done": False}


def perturb(m, rng):
    """m: float32 HxW in {0,1} -> a plausible predicted-mask version of it."""
    mb = (m > 0.5).astype(np.uint8)
    r = int(rng.integers(1, 4)); k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    mb = cv2.erode(mb, k) if rng.random() < 0.5 else cv2.dilate(mb, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mb, connectivity=8)
    for j in range(1, n):                                          # drop a few small blobs
        if st[j, cv2.CC_STAT_AREA] < 150 and rng.random() < 0.5:
            mb[lab == j] = 0
    return mb.astype(np.float32)


class PaintedDataset(T.SignDataset):
    def __getitem__(self, i):
        item = super().__getitem__(i)
        if not isinstance(item, (tuple, list)) or len(item) < 3:
            raise RuntimeError("SignDataset item is not (x, y, occ_mask, ...): the wrapper needs adapting to your dataset")
        x, y, om, tail = item[0], item[1], item[2], tuple(item[3:])
        if not _CHECKED["done"]:
            _CHECKED["done"] = True
            lo, hi = float(x[:3].min()), float(x[:3].max())
            if x.shape[0] != 5 or y.shape[0] != 3 or lo < -1e-3 or hi > 1 + 1e-3 or float(y.min()) < -1e-3 or float(y.max()) > 1 + 1e-3:
                raise RuntimeError(f"unexpected tensor layout: x {tuple(x.shape)} range [{lo:.2f},{hi:.2f}], y {tuple(y.shape)} "
                                   "(expected x = 5 ch [RGB 0-1, mask, dilated mask], y = RGB 0-1)")
            d = torch.nn.functional.max_pool2d(x[3:4].unsqueeze(0), 15, 1, 7)[0]
            print(f"  [check] dilation channel vs max_pool 15x15 of the mask: max abs diff {float((d - x[4:5]).abs().max()):.3f}"
                  f" (0 = same rule as the pipeline)")
        if not self.augment:
            return item
        rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)); H, W = y.shape[1:]
        if np.random.rand() < CFG["paint_p"]:
            s = self.samples[i]
            bb = cv2.imread(s["bbox_path"], cv2.IMREAD_GRAYSCALE)
            ys, xs = np.where(cv2.resize(bb, (W, H), interpolation=cv2.INTER_NEAREST) > 127) if bb is not None else ([], [])
            if len(xs):
                lvl = s.get("occ_level", s.get("level"))
                lvl = int(lvl) if lvl not in (None, "") else int(rng.integers(10, 81))
                frac = float(np.clip(lvl / 100.0 + rng.uniform(-0.05, 0.05), 0.05, 0.85))
                base = (y.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1].copy()      # RGB -> BGR
                mk = np.zeros((H, W), bool)
                FT.foliage_on_box(base, mk, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), frac,
                                  CFG["styles"][int(rng.integers(len(CFG["styles"])))], rng)
                x = x.clone(); x[:3] = torch.from_numpy(base[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
                mf = mk.astype(np.float32)
                om = torch.from_numpy(mf).reshape(om.shape).to(om.dtype)
                x[3] = torch.from_numpy(mf); x[4] = torch.from_numpy(cv2.dilate(mf, np.ones((15, 15), np.uint8)))
                item = (x, y, om) + tail
        if np.random.rand() < CFG["noisy_p"]:
            x, y, om = item[0], item[1], item[2]
            pm = perturb(x[3].numpy().copy(), rng)
            x = x.clone(); x[3] = torch.from_numpy(pm); x[4] = torch.from_numpy(cv2.dilate(pm, np.ones((15, 15), np.uint8)))
            item = (x, y, om) + tuple(item[3:])
        return item


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="occ_dataset"); ap.add_argument("--manifest", default=None)
    ap.add_argument("--letter", default="E"); ap.add_argument("--suffix", default="_fol")
    ap.add_argument("--styles", nargs="+", default=["needle", "grass"], choices=FT.STYLES)
    ap.add_argument("--paint-p", type=float, default=0.5); ap.add_argument("--noisy-mask-p", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    if a.suffix in PROTECTED_SUFFIX:
        raise SystemExit(f"refusing suffix '{a.suffix}': it would overwrite an existing model; use e.g. _fol")
    CFG.update(styles=a.styles, paint_p=a.paint_p, noisy_p=a.noisy_mask_p)
    if a.seed is not None:
        T.SEED = a.seed
    if a.epochs is not None:
        T.EPOCHS = a.epochs
    T.MANIFEST = a.manifest or os.path.join(a.data_root, "manifest_crops.json")
    T.set_seed(T.SEED)
    train, val = T.load_split(T.MANIFEST, a.data_root)
    cfg = next(c for c in T.MODELS if c["name"].split("_")[1] == a.letter)
    cfg = dict(cfg, save_dir=cfg["save_dir"] + a.suffix)
    print(f"Model {a.letter} with varied foliage: styles {a.styles} p={a.paint_p}, noisy-mask p={a.noisy_mask_p} -> {cfg['save_dir']}/{cfg['ckpt']}")
    T.SignDataset = PaintedDataset                    # train_model builds its datasets from this module-level name
    T.train_model(cfg, train, val)


if __name__ == "__main__":
    main()
