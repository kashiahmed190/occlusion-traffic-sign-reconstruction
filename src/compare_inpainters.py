#!/usr/bin/env python
"""
compare_inpainters.py - reconstruction baselines for the thesis (Chapter 5): OpenCV Telea, OpenCV Navier-Stokes, pretrained LaMa
and the trained Model E, all given the SAME exact occluder mask on the SAME true sign boxes of the test photographs.
Nothing is trained or tuned on the test split: the OpenCV inpainting radius is chosen on the validation split.

  python compare_inpainters.py --manifest occ_dataset/manifest_photos.json --data-root occ_dataset \
      --lama-weights big-lama.pt --suffix _v2 --tag recon_cmp --examples 6

Protocol (identical for every method)
  * crops: square 256 px crop around each ground-truth sign box (U.crop_square, as in diag_patch_stages.py); boxes < --min-side skipped
  * mask: exact photo-level occluder mask cropped to the box (so reconstruction quality is isolated from mask quality)
  * every method fills the mask dilated by --dil-px (default 4, the pipeline's paste-back dilation); outside it the occluded pixels are kept
  * Model E gets [crop, mask, 15x15 dilation of the mask] exactly as in the pipeline; LaMa gets the dilated mask
  * metrics against the clean crop: PSNR (whole crop), PSNR and MAE (0-255) inside the exact occluder mask, SSIM (whole crop)
  * 95% intervals resample photographs; paired differences between methods use the same boxes

Optional --lama-ft-weights: LaMa fine-tuned on the road-photo train split by finetune_lama.py (adds the row 'lama_ft').
LaMa: pass the TorchScript file big-lama.pt (the weights used by the simple-lama-inpainting package) with --lama-weights. Without it LaMa is
skipped. Note torch.jit.load runs code stored in the file: download it from a source you trust and check its checksum.
Outputs: <tag>/per_box.csv, <tag>/summary.json, <tag>/examples/*.jpg and printed tables.
"""
import os, json, csv, argparse
import numpy as np, cv2, torch
import torch.nn.functional as F
import pipeline_utils as U
import evaluate_test_v2 as EV
T = EV.T
DEVICE = T.DEVICE


def rd(path, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(path, flag)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if flag == cv2.IMREAD_COLOR else im


def boot_mean(v, g, rng, R=1000):
    v, g = np.asarray(v, float), np.asarray(g)
    ok = np.isfinite(v); v, g = v[ok], g[ok]
    ids = np.unique(g); s = np.array([v[g == i].sum() for i in ids]); n = np.array([(g == i).sum() for i in ids])
    m = []
    for _ in range(R):
        k = rng.integers(0, len(ids), len(ids)); m.append(s[k].sum() / max(n[k].sum(), 1))
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def psnr(a, b, m=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[m].mean() if m is not None else d.mean()
    return 100.0 if mse <= 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    m1, m2 = k(a), k(b)
    s11, s22, s12 = k(a * a) - m1 ** 2, k(b * b) - m2 ** 2, k(a * b) - m1 * m2
    return float((((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s11 + s22 + C2))).mean())


def dilate(m, px):
    if px <= 0:
        return m.copy()
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0


def load_lama(path):
    net = torch.jit.load(path, map_location=DEVICE).eval()

    def run(img_u8, mask_bool):
        h, w = mask_bool.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        x = torch.from_numpy(img_u8).permute(2, 0, 1).float().div(255).unsqueeze(0)
        m = torch.from_numpy(mask_bool.astype(np.float32))[None, None]
        x, m = F.pad(x, (0, pw, 0, ph), mode="reflect"), F.pad(m, (0, pw, 0, ph), mode="reflect")
        with torch.inference_mode():
            y = net(x.to(DEVICE), m.to(DEVICE))[0].float().cpu()[:, :h, :w]
        if float(y.max()) > 1.5:                         # some exports return 0-255
            y = y / 255.0
        return (y.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    return run


def cv_method(flag, radius):
    return lambda img, m: cv2.inpaint(img, (m * 255).astype(np.uint8), radius, flag)


def metrics(pred, clean, mask):
    return dict(psnr=psnr(pred, clean), psnr_hidden=psnr(pred, clean, mask),
                mae_hidden=float(np.abs(pred.astype(np.float32) - clean.astype(np.float32))[mask].mean()), ssim=ssim(pred, clean))


def process(recs, a, methods, recon, rng_ex=None, ex_dir=None, ex_levels=(), ex_budget=0):
    S = 256
    pid = {s: i for i, s in enumerate(sorted({r["stem"] for r in recs}))}
    rows, shown = [], 0
    for n, r in enumerate(recs):
        clean = rd(os.path.join(a.data_root, r["clean_path"]))
        H, W = clean.shape[:2]
        boxes = [o[1:] for o in U.parse_voc(os.path.join(a.xml, r["stem"] + ".xml"), W, H) if o[0] in U.CLASSES]
        boxes = [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) >= a.min_side]
        if not boxes:
            continue
        occp = rd(os.path.join(a.data_root, r["occ_path"]))
        mk = rd(os.path.join(a.data_root, r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        m3 = np.repeat(((mk > 127) * 255).astype(np.uint8)[:, :, None], 3, 2)
        for k, b in enumerate(boxes):
            co, _ = U.crop_square(occp, b, S, 0.0); cc, _ = U.crop_square(clean, b, S, 0.0)
            cm = U.crop_square(m3, b, S, 0.0)[0][:, :, 0] > 127
            if cm.sum() < 20:
                continue
            D = dilate(cm, a.dil_px)
            outs = {"input": co}
            for name, fn in methods.items():
                if name == "modelE":
                    x = torch.from_numpy(co).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)
                    mt = torch.from_numpy(cm.astype(np.float32))[None, None].to(DEVICE)
                    with torch.no_grad():
                        y = recon(torch.cat([x, mt, F.max_pool2d(mt, 15, 1, 7)], 1)).clamp(0, 1)
                    pr = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                else:
                    pr = fn(co, D)
                outs[name] = np.where(D[:, :, None], pr, co)
            d = dict(stem=r["stem"], pid=pid[r["stem"]], level=int(r["level"]), box_k=k, share=float(cm.mean()))
            for name, o in outs.items():
                for mname, v in metrics(o, cc, cm).items():
                    d[f"{mname}__{name}"] = v
            rows.append(d)
            if ex_dir and shown < ex_budget and int(r["level"]) in ex_levels and k == 0:
                tiles = [co, np.repeat((cm * 255).astype(np.uint8)[:, :, None], 3, 2)] + [outs[x] for x in outs if x != "input"] + [cc]
                names = ["occluded", "mask"] + [x for x in outs if x != "input"] + ["clean"]
                strip = np.concatenate([cv2.putText(t.copy(), nm, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1) for t, nm in zip(tiles, names)], 1)
                cv2.imwrite(os.path.join(ex_dir, f"{r['stem']}_L{r['level']}_b{k}.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)); shown += 1
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(recs)} records")
    return rows


def pick(recs_all, split, a):
    recs = recs_all[split]
    if a.limit:
        stems = sorted({r["stem"] for r in recs}); keep = set(stems[::max(1, len(stems) // a.limit)][:a.limit])
        recs = [r for r in recs if r["stem"] in keep]
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--xml", default="e"); ap.add_argument("--min-side", type=int, default=32)
    ap.add_argument("--lama-weights", default=None)
    ap.add_argument("--lama-ft-weights", default=None, help="LaMa fine-tuned on the road-photo train split (finetune_lama.py output); adds the method 'lama_ft'")
    ap.add_argument("--recon-letter", default="E"); ap.add_argument("--suffix", default="_v2")
    ap.add_argument("--radii", type=int, nargs="+", default=[3, 5, 9]); ap.add_argument("--dil-px", type=int, default=4)
    ap.add_argument("--select-limit", type=int, default=0, help="use only this many validation photos for choosing the radius (0 = all)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", required=True)
    ap.add_argument("--examples", type=int, default=0); ap.add_argument("--example-levels", type=int, nargs="+", default=[30, 60])
    a = ap.parse_args()

    cfgE = next(c for c in T.MODELS if c["name"].split("_")[1] == a.recon_letter)
    recon, ep = EV.load_model(cfgE, os.path.join(cfgE["save_dir"] + a.suffix, cfgE["ckpt"]))
    print(f"Model {a.recon_letter} {cfgE['name']} epoch {ep} | manifest {a.manifest}")
    lama = load_lama(a.lama_weights) if a.lama_weights else None
    lama_ft = load_lama(a.lama_ft_weights) if a.lama_ft_weights else None
    if lama is None:
        print("LaMa skipped (no --lama-weights)")
    man = json.load(open(a.manifest))
    os.makedirs(a.tag, exist_ok=True)

    # 1. radius selection on validation (OpenCV only, error measured inside the occluder)
    cvm = {f"telea_r{r}": cv_method(cv2.INPAINT_TELEA, r) for r in a.radii}
    cvm.update({f"ns_r{r}": cv_method(cv2.INPAINT_NS, r) for r in a.radii})
    val = pick(man, "val", argparse.Namespace(**{**vars(a), "limit": a.select_limit}))
    vrows = process(val, a, cvm, recon)
    best = {}
    for fam in ("telea", "ns"):
        sc = {r: np.mean([d[f"mae_hidden__{fam}_r{r}"] for d in vrows]) for r in a.radii}
        best[fam] = min(sc, key=sc.get)
        print(f"  validation MAE inside occluder, {fam}: " + "  ".join(f"r={r}: {v:.3f}" for r, v in sc.items()) + f"  -> chosen r={best[fam]}")

    # 2. test, run once
    methods = {"telea": cv_method(cv2.INPAINT_TELEA, best["telea"]), "ns": cv_method(cv2.INPAINT_NS, best["ns"])}
    if lama is not None:
        methods["lama"] = lama
    if lama_ft is not None:
        methods["lama_ft"] = lama_ft
    methods["modelE"] = None
    ex_dir = os.path.join(a.tag, "examples") if a.examples else None
    if ex_dir:
        os.makedirs(ex_dir, exist_ok=True)
    test = pick(man, "test", a)
    rows = process(test, a, methods, recon, ex_dir=ex_dir, ex_levels=tuple(a.example_levels), ex_budget=a.examples)
    keys = sorted({k for d in rows for k in d})
    with open(os.path.join(a.tag, "per_box.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    names = ["input"] + list(methods)
    mets = ["psnr", "psnr_hidden", "mae_hidden", "ssim"]
    g = np.array([d["pid"] for d in rows]); rng = np.random.default_rng(0)
    out = {"tag": a.tag, "manifest": a.manifest, "n_boxes": len(rows), "n_photos": int(len(set(g))), "radii_chosen": best,
           "dil_px": a.dil_px, "overall": {}, "paired": {}, "per_level": {}}
    for nm in names:
        out["overall"][nm] = {m: dict(zip(("mean", "lo", "hi"), boot_mean([d[f"{m}__{nm}"] for d in rows], g, rng))) for m in mets}
    pairs = [("modelE", "lama"), ("modelE", "lama_ft"), ("lama_ft", "lama"), ("lama_ft", "telea"), ("modelE", "telea"), ("modelE", "ns"),
             ("lama", "telea"), ("lama", "ns"), ("telea", "ns"), ("modelE", "input")]
    for x, y in pairs:
        if x in names and y in names:
            out["paired"][f"{x}-{y}"] = {m: dict(zip(("mean", "lo", "hi"), boot_mean([d[f"{m}__{x}"] - d[f"{m}__{y}"] for d in rows], g, rng))) for m in mets}
    for L in sorted({d["level"] for d in rows}):
        sel = [d for d in rows if d["level"] == L]
        out["per_level"][str(L)] = {nm: {m: float(np.mean([d[f"{m}__{nm}"] for d in sel])) for m in ("psnr_hidden", "mae_hidden")} for nm in names}
    json.dump(out, open(os.path.join(a.tag, "summary.json"), "w"), indent=2)

    print(f"\n{out['n_boxes']} sign boxes from {out['n_photos']} test photos; all methods fill the mask dilated by {a.dil_px} px (exact masks)")
    print(f"{'method':8s} {'PSNR all':>20s} {'PSNR hidden':>22s} {'MAE hidden (0-255)':>24s} {'SSIM':>20s}")
    f_ = lambda v: "{mean:7.3f} [{lo:7.3f},{hi:7.3f}]".format(**v)
    for nm in names:
        o = out["overall"][nm]
        print(f"{nm:8s} {f_(o['psnr'])} {f_(o['psnr_hidden'])} {f_(o['mae_hidden'])} {f_(o['ssim'])}")
    print("\nPAIRED DIFFERENCES (first minus second; higher is better except MAE, where lower is better)")
    for k, o in out["paired"].items():
        print(f"  {k:14s} PSNR-hidden {f_(o['psnr_hidden'])}   MAE {f_(o['mae_hidden'])}   SSIM {f_(o['ssim'])}")
    print("\nHIDDEN-REGION PSNR (dB) per occlusion level")
    print("  level   " + "  ".join(f"{nm:>8s}" for nm in names))
    for L, v in out["per_level"].items():
        print(f"  {L:>4s}%   " + "  ".join(f"{v[nm]['psnr_hidden']:8.2f}" for nm in names))
    print(f"\nsaved to {a.tag}/")


if __name__ == "__main__":
    main()
