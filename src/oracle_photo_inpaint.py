#!/usr/bin/env python
"""
oracle_photo_inpaint.py - how much could a FOLIAGE-FIRST pipeline recover?   (an UPPER BOUND, not a deployable system)

The deployed pipeline only repairs boxes that the first-pass detector proposes, and the clean-trained YOLO often proposes
none for a heavily occluded sign. Here the foliage is located WITHOUT the detector: the exact photo-level foliage mask
(mask_path of the manifest) is used as an oracle, Model E repairs it, and the detector then runs on the repaired photo.

Variants
  never    detector on the occluded photo (baseline)
  gtbox    oracle LOCATION + oracle MASK: a window around every ground-truth sign box is repaired (the window is the
           square crop Model E was trained on)                                   -> best case: perfect mask stage + perfect localisation
  tiles    oracle MASK only: the photo is tiled with --tile px windows (stride --stride), every window whose foliage
           share is >= --min-share is repaired; no ground-truth boxes are used     -> a foliage-first pipeline with a perfect mask detector
Final detections = first-pass U second-pass (class-wise NMS), as in full_pipeline.py. Same matching rule (IoU 0.5, class
must match, confidence >= --conf-accept), same bootstrap over photographs, same paired difference against `never`.

  python oracle_photo_inpaint.py --manifest occ_foliage_maple/manifest_photos.json --data-root occ_foliage_maple \
      --weights yolo_runs_v2/sign_detector_clean_v2/weights/best.pt --suffix _fol --out oracle_maple_cleanyolo
Run it with the same --weights / --suffix as the pipeline run it is compared with.
"""
import os, json, csv, argparse, time
import numpy as np, cv2, torch
import torch.nn.functional as F
import pipeline_utils as U
import full_pipeline as FP

DEVICE = FP.DEVICE
S = 256


def load_model_e(a):
    cfgE = next(c for c in FP.T.MODELS if c["name"].split("_")[1] == a.recon_letter)
    recon, ep = FP.EV.load_model(cfgE, os.path.join(cfgE["save_dir"] + a.suffix, cfgE["ckpt"]))
    print(f"reconstruction: {cfgE['name']} epoch {ep} ({cfgE['save_dir'] + a.suffix})")
    return recon


def window_jobs(photo, fmask, boxes):
    """boxes: list of square-ish boxes -> list of (crop RGB 256, mask crop 256 uint8, window, box) with non-empty mask."""
    jobs = []
    m3 = np.repeat((fmask.astype(np.uint8) * 255)[:, :, None], 3, 2)
    for b in boxes:
        crop, win = U.crop_square(photo, b, S, 0.0)
        mc, _ = U.crop_square(m3, b, S, 0.0)
        mc = (mc[:, :, 0] > 127).astype(np.uint8)
        if mc.sum() > 0:
            jobs.append((crop, mc, win, b))
    return jobs


@torch.no_grad()
def repair(photo, jobs, recon, a):
    if not jobs:
        return photo
    out = photo.copy()
    for k in range(0, len(jobs), 16):
        chunk = jobs[k:k + 16]
        x = torch.from_numpy(np.stack([j[0] for j in chunk])).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
        m = torch.from_numpy(np.stack([j[1] for j in chunk])).float().unsqueeze(1).to(DEVICE)
        y = recon(torch.cat([x, m, F.max_pool2d(m, 15, 1, 7)], 1)).clamp(0, 1)
        y = (y.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
        for j, rec in zip(chunk, y):
            U.paste_back(out, rec, j[1], j[2], mode="mask", dil_px=a.dil_px, box=j[3])
    return out


@torch.no_grad()
def pred_jobs(photo, boxes, occ, thr, min_share):
    """OccDet-Net on every window; windows whose PREDICTED foliage share >= min_share are repaired with the PREDICTED mask."""
    jobs, crops, wins = [], [], []
    for b in boxes:
        crop, win = U.crop_square(photo, b, S, 0.0); crops.append(crop); wins.append((win, b))
    for k in range(0, len(crops), 32):
        x = torch.from_numpy(np.stack(crops[k:k + 32])).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
        logit, _ = occ(x); pm = (torch.sigmoid(logit) > thr)[:, 0].cpu().numpy().astype(np.uint8)
        for i in range(len(pm)):
            if pm[i].mean() >= min_share:
                jobs.append((crops[k + i], pm[i], wins[k + i][0], wins[k + i][1]))
    return jobs


@torch.no_grad()
def coarse_mask(photo, boxes, occ, thr):
    """predicted foliage mask of the whole photo: OccDet-Net on every tile, windows OR-ed together."""
    full = np.zeros(photo.shape[:2], np.uint8)
    crops, wins = [], []
    for b in boxes:
        crop, win = U.crop_square(photo, b, S, 0.0); crops.append(crop); wins.append(win)
    for k in range(0, len(crops), 32):
        x = torch.from_numpy(np.stack(crops[k:k + 32])).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
        logit, _ = occ(x); pm = (torch.sigmoid(logit) > thr)[:, 0].cpu().numpy().astype(np.uint8)
        for i in range(len(pm)):
            x0, y0, sd = wins[k + i]; mm = cv2.resize(pm[i], (sd, sd), interpolation=cv2.INTER_NEAREST)
            ya, xa = max(0, y0), max(0, x0); yb, xb = min(full.shape[0], y0 + sd), min(full.shape[1], x0 + sd)
            if yb > ya and xb > xa:
                full[ya:yb, xa:xb] |= mm[ya - y0:yb - y0, xa - x0:xb - x0]
    return full


def comp_boxes(full, a):
    """connected components of the (dilated) predicted foliage -> square context boxes sized to each component."""
    k = max(1, a.comp_dilate)
    dil = cv2.dilate(full, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    comps = sorted([j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= a.comp_min_area], key=lambda j: -st[j, cv2.CC_STAT_AREA])[:a.comp_max]
    boxes = []
    for j in comps:
        x, y, w, h = st[j, :4]; side = max(w, h) * (1 + 2 * a.comp_margin); cx, cy = x + w / 2, y + h / 2
        boxes.append((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    return boxes


def tile_boxes(fmask, tile, stride, min_share):
    H, W = fmask.shape; boxes = []
    for y0 in range(0, max(H - tile, 0) + stride, stride):
        for x0 in range(0, max(W - tile, 0) + stride, stride):
            x1, y1 = min(x0 + tile, W), min(y0 + tile, H)
            if x1 - x0 < tile // 2 or y1 - y0 < tile // 2:
                continue
            if fmask[y0:y1, x0:x1].mean() >= min_share:
                boxes.append((float(x0), float(y0), float(x0 + tile), float(y0 + tile)))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--xml", default="e"); ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--weights", default="yolo_runs_v2/sign_detector_clean_v2/weights/best.pt")
    ap.add_argument("--detector", default="yolo", choices=["yolo", "frcnn"]); ap.add_argument("--yolo-repo", default=None)
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--det-iou", type=float, default=0.45)
    ap.add_argument("--conf-prop", type=float, default=0.05); ap.add_argument("--conf-accept", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.5); ap.add_argument("--iou-eval", type=float, default=0.5)
    ap.add_argument("--min-side", type=int, default=32); ap.add_argument("--dil-px", type=int, default=4)
    ap.add_argument("--recon-letter", default="E"); ap.add_argument("--suffix", default="_fol")
    ap.add_argument("--variants", nargs="+", default=["gtbox", "tiles"], choices=["gtbox", "tiles", "tiles_pred", "comp_pred"])
    ap.add_argument("--tile", type=int, default=192); ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--min-share", type=float, default=0.02, help="oracle tiles: min foliage share of a window")
    ap.add_argument("--occ-ckpt", default="occ_detector_C1/best_occdet.pth", help="tiles_pred: OccDet-Net used to find the foliage")
    ap.add_argument("--pred-min-share", type=float, default=0.02, help="tiles_pred: repair a window if the PREDICTED foliage share >= this")
    ap.add_argument("--examples", type=int, default=0, help="save before/after/mask pictures for the first N photos (levels --example-levels, default 30 60)")
    ap.add_argument("--comp-dilate", type=int, default=15, help="comp_pred: dilation (px) that merges nearby predicted-foliage fragments")
    ap.add_argument("--comp-margin", type=float, default=0.25, help="comp_pred: context margin around a component (fraction of its side)")
    ap.add_argument("--comp-min-area", type=int, default=300, help="comp_pred: ignore components smaller than this (px, after dilation)")
    ap.add_argument("--comp-max", type=int, default=12, help="comp_pred: at most this many components per photo")
    ap.add_argument("--clean-control", action="store_true", help="also repair the CLEAN photos with tiles_pred/comp_pred (no foliage: nothing should change)")
    ap.add_argument("--example-levels", type=int, nargs="+", default=[30, 60])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="oracle_photo_inpaint")
    a = ap.parse_args()

    det = FP.SignDetector(a.detector, a.weights, a.conf_prop, a.det_iou, a.imgsz, a.yolo_repo)
    recon = load_model_e(a)
    occ, occ_thr = None, 0.5
    if "tiles_pred" in a.variants or "comp_pred" in a.variants:
        occ, occ_thr, _ = FP.OD.load_detector(a.occ_ckpt); print(f"OccDet-Net {a.occ_ckpt} (thr {occ_thr})")
    recs_in = json.load(open(a.manifest))[a.split]
    stems = sorted({r["stem"] for r in recs_in})
    if a.limit:
        keep = set(stems[::max(1, len(stems) // a.limit)][:a.limit]); recs_in = [r for r in recs_in if r["stem"] in keep]; stems = sorted(keep)
    by = {}
    for r in recs_in:
        by.setdefault(r["stem"], {})[int(r["level"])] = r
    recs, t0 = [], time.time()
    for n, stem in enumerate(stems):
        any_r = next(iter(by[stem].values()))
        clean = FP.imread_rgb(os.path.join(a.data_root, any_r["clean_path"]))
        gtb, gtc = FP.gt_for(a, stem, clean.shape)
        b, s, c = det.detect(clean); k = s >= a.conf_accept
        recs.append(dict(cond="clean", stem=stem, level=0, n_win=0, **U.match(gtb, gtc, (b[k], s[k], c[k]), a.iou_eval)))
        if a.clean_control:
            for v in [x for x in a.variants if x in ("tiles_pred", "comp_pred")]:
                tb = tile_boxes(np.ones(clean.shape[:2]), a.tile, a.stride, 0.0)
                jobs = pred_jobs(clean, tb, occ, occ_thr, a.pred_min_share) if v == "tiles_pred" else pred_jobs(clean, comp_boxes(coarse_mask(clean, tb, occ, occ_thr), a), occ, occ_thr, a.pred_min_share)
                p2 = repair(clean, jobs, recon, a); b2, s2, c2 = det.detect(p2); k2 = s2 >= a.conf_accept
                final = U.merge_dets((b[k], s[k], c[k]), (b2[k2], s2[k2], c2[k2]), a.nms_iou)
                recs.append(dict(cond=f"clean_{v}", stem=stem, level=0, n_win=len(jobs), **U.match(gtb, gtc, final, a.iou_eval)))
        for L in sorted(by[stem]):
            r = by[stem][L]
            photo = FP.imread_rgb(os.path.join(a.data_root, r["occ_path"]))
            fm = cv2.imread(os.path.join(a.data_root, r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 127
            b, s, c = det.detect(photo); k = s >= a.conf_accept
            first = (b[k], s[k], c[k])
            recs.append(dict(cond="never", stem=stem, level=L, n_win=0, **U.match(gtb, gtc, first, a.iou_eval)))
            for v in a.variants:
                if v == "gtbox":
                    jobs = window_jobs(photo, fm, [tuple(x) for x in gtb if max(x[2] - x[0], x[3] - x[1]) >= a.min_side])
                elif v == "tiles":
                    jobs = window_jobs(photo, fm, tile_boxes(fm, a.tile, a.stride, a.min_share))
                elif v == "tiles_pred":                                       # predicted mask, no ground truth at all
                    jobs = pred_jobs(photo, tile_boxes(np.ones(fm.shape), a.tile, a.stride, 0.0), occ, occ_thr, a.pred_min_share)
                else:                                                         # comp_pred: scale-adaptive windows around predicted foliage components
                    cm = coarse_mask(photo, tile_boxes(np.ones(fm.shape), a.tile, a.stride, 0.0), occ, occ_thr)
                    jobs = pred_jobs(photo, comp_boxes(cm, a), occ, occ_thr, a.pred_min_share)
                p2 = repair(photo, jobs, recon, a)
                b2, s2, c2 = det.detect(p2); k2 = s2 >= a.conf_accept
                final = U.merge_dets(first, (b2[k2], s2[k2], c2[k2]), a.nms_iou)
                recs.append(dict(cond=v, stem=stem, level=L, n_win=len(jobs), **U.match(gtb, gtc, final, a.iou_eval)))
                if a.examples and n < a.examples and L in a.example_levels:
                    ex = os.path.join(a.out, "examples"); os.makedirs(ex, exist_ok=True)
                    pm_full = np.zeros(photo.shape[:2], np.uint8)
                    for j in jobs:
                        x0, y0, sd = j[2]; mm = cv2.resize(j[1], (sd, sd), interpolation=cv2.INTER_NEAREST)
                        ya, xa = max(0, y0), max(0, x0); yb, xb = min(pm_full.shape[0], y0 + sd), min(pm_full.shape[1], x0 + sd)
                        if yb > ya and xb > xa:
                            pm_full[ya:yb, xa:xb] |= mm[ya - y0:yb - y0, xa - x0:xb - x0]
                    sheet = np.hstack([photo, p2, np.repeat(pm_full[:, :, None] * 255, 3, 2)])
                    cv2.imwrite(os.path.join(ex, f"{v}_{stem}_L{L}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(stems)} photos ({time.time() - t0:.0f}s)")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "per_record.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    ctrl = [f"clean_{v}" for v in a.variants if v in ("tiles_pred", "comp_pred")] if a.clean_control else []
    names = ["clean", "never"] + a.variants + ctrl
    sid = {s_: i for i, s_ in enumerate(stems)}; rng = np.random.default_rng(0)
    def arrays(cond, level=None):
        rr = [r for r in recs if r["cond"] == cond and ((r["level"] == 0) if cond.startswith("clean") else (r["level"] > 0 if level is None else r["level"] == level))]
        return (np.array([sid[r["stem"]] for r in rr]), *[np.array([r[k] for r in rr]) for k in ("tp", "fp", "fn", "loc_tp")])
    out = {"manifest": a.manifest, "weights": a.weights, "suffix": a.suffix, "n_photos": len(stems), "overall": {}, "per_level": {}, "paired_vs_never": {}}
    base = arrays("never")
    for nme in names:
        g, tp, fp, fn, lt = arrays(nme)
        out["overall"][nme] = U.boot_prf(g, tp, fp, fn, lt, rng)
        if nme in ctrl:                                                   # repaired clean photo minus the untouched clean photo
            cb = arrays("clean"); out["paired_vs_never"][nme + "  (minus clean)"] = U.boot_prf(g, tp, fp, fn, lt, rng, other=cb[1:5])["diff"]
        elif nme not in ("clean", "never"):
            out["paired_vs_never"][nme] = U.boot_prf(g, tp, fp, fn, lt, rng, other=base[1:5])["diff"]
        for L in (sorted({r["level"] for r in recs if r["level"] > 0}) if not nme.startswith("clean") else []):
            g2, tp2, fp2, fn2, _ = arrays(nme, L)
            out["per_level"].setdefault(nme, {})[str(L)] = dict(zip(("precision", "recall", "f1"), U.prf(tp2.sum(), fp2.sum(), fn2.sum())))
    out["mean_windows_repaired_per_photo_level"] = {v: float(np.mean([r["n_win"] for r in recs if r["cond"] == v])) for v in a.variants}
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=2)

    f_ = lambda d: f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
    print(f"\nORACLE FOLIAGE-FIRST on {a.split} photos ({len(stems)}), IoU {a.iou_eval}, class must match, conf >= {a.conf_accept}")
    print(f"{'condition':12s}{'precision':>24s}{'recall':>24s}{'F1':>24s}")
    for nme in names:
        o = out["overall"][nme]; print(f"{nme:12s}{f_(o['precision']):>24s}{f_(o['recall']):>24s}{f_(o['f1']):>24s}")
    print("\nPAIRED DIFFERENCE vs 'never' (clean_* rows: vs the untouched clean photo; should be ~0)")
    for nme, d in out["paired_vs_never"].items():
        print(f"  {nme:8s} recall {d['recall']['mean']:+.3f} [{d['recall']['lo']:+.3f},{d['recall']['hi']:+.3f}]   "
              f"precision {d['precision']['mean']:+.3f} [{d['precision']['lo']:+.3f},{d['precision']['hi']:+.3f}]   "
              f"F1 {d['f1']['mean']:+.3f} [{d['f1']['lo']:+.3f},{d['f1']['hi']:+.3f}]")
    print("\nRECALL per level      " + "".join(f"{L:>7s}%" for L in out["per_level"]["never"]))
    for nme in ["never"] + a.variants:
        print(f"{nme:20s}" + "".join(f"{out['per_level'][nme][L]['recall']:8.3f}" for L in out["per_level"][nme]))
    print(f"\nwindows repaired per photo and level: {out['mean_windows_repaired_per_photo_level']}\nsaved to {a.out}/")


if __name__ == "__main__":
    main()
