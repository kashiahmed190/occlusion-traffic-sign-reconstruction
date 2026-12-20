#!/usr/bin/env python3
"""
occlusion_generator.py - seeded, exact-coverage vegetation occlusion for WHOLE photos and CROPPED signs.

What it fixes compared with the old notebook
  * every sign in every photo is controlled (not just the first XML object)
  * coverage is solved per object by a search over placement (no row-major trimming, no bottom bias)
  * coverage is defined once: share of the sign's XML bounding box whose effective alpha >= alpha_thr
  * every sample is reproducible (seed derived from seed|photo|object|level) and gets a metadata row
  * misses are flagged, never silently saved as a level they do not belong to
  * crops are cut from the SAME occluded photo, so photo-level and crop-level masks are consistent
  * only the TREE's own pixels are pasted (alpha from the tree RGB, not from the black/white matte)
  * foliage is placed only on the sign box by default, and the occlusion mask is exactly the foliage on the sign
  * saves occlusion masks AND visible-sign masks AND bbox masks for both photos and crops

Compositing (per object, n passes with small jitter, premultiplied alpha):
      bg_i = a_i * T_i + (1 - a_i) * bg_{i-1}          A = 1 - prod_i (1 - a_i)
      occluded pixel  <=>  A >= alpha_thr (default 0.5)
      visible-sign    =    bbox AND NOT occluded
      coverage        =    |bbox AND occluded| / |bbox|

Step 1  (once):   python occlusion_generator.py prep-asset --asset b.jpeg --out occluder_rgba.png
                  -> open occluder_rgba_preview.png: it must show only tree pixels, no white/checker patches.
                     (--fg-mode leaves keeps only green/yellow foliage and drops trunk and branches)
Step 2:           python occlusion_generator.py generate --photos d --xml e --asset occluder_rgba.png \
                         --out occ_dataset --split traintestsplit/data_split_v2.json --workers 4
"""
import argparse, csv, hashlib, json, math, os, sys, zlib
from multiprocessing import Pool
import numpy as np, cv2
import xml.etree.ElementTree as ET

cv2.setNumThreads(1)
LEVELS = [10, 20, 30, 40, 50, 60, 70, 80]


# ----------------------------------------------------------------------------- asset
def tree_foreground(tree_bgr, mode, bg_sat, bg_val):
    """True where the pixel belongs to the tree (not the neutral light checkerboard/white backdrop)."""
    hsv = cv2.cvtColor(tree_bgr, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    fg = ~((sat <= bg_sat) & (val >= bg_val))
    if mode == "leaves":                       # green/yellow foliage only, no trunk or branches
        fg &= (h >= 15) & (h <= 95) & (sat >= 50)
    return fg


def cmd_prep(a):
    im = cv2.imread(a.asset)
    if im is None:
        sys.exit(f"cannot read {a.asset}")
    H, W = im.shape[:2]
    mid = W // 2
    left, right = im[:, :mid], im[:, mid:]
    th, tw = min(a.tree_h, H), min(a.tree_w, left.shape[1])
    tree = left[:th, :tw].copy()
    print(f"asset {W}x{H}; tree crop {tw}x{th}; alpha source: {a.alpha_source}; foreground mode: {a.fg_mode}")
    fg = tree_foreground(tree, a.fg_mode, a.bg_sat, a.bg_val).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))          # drop isolated specks
    dark = cv2.cvtColor(tree, cv2.COLOR_BGR2HSV)[..., 2] < 35                     # black divider lines / borders
    fg[:, dark.mean(axis=0) > 0.9] = 0
    fg[dark.mean(axis=1) > 0.9, :] = 0
    if a.alpha_source in ("matte", "both"):
        matte = cv2.cvtColor(right[:th, a.matte_offset:a.matte_offset + tw], cv2.COLOR_BGR2GRAY)
        if matte.shape[:2] != tree.shape[:2]:
            sys.exit("matte crop differs in size from the tree crop; fix --matte-offset/--tree-w or use --alpha-source rgb")
        m = (matte > 127).astype(np.uint8)
        fg = m if a.alpha_source == "matte" else (fg & m)
    if a.erode > 0:                                                                 # remove pale checker fringe
        fg = cv2.erode(fg, np.ones((3, 3), np.uint8), iterations=a.erode)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 0.7)
    alpha[alpha < 0.15] = 0
    alpha8 = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(a.out, np.dstack([tree, alpha8]))
    prev = np.full(tree.shape, 128, np.float32)
    al = alpha[..., None]
    prev = al * tree + (1 - al) * prev
    pv = os.path.splitext(a.out)[0] + "_preview.png"
    cv2.imwrite(pv, cv2.resize(prev.astype(np.uint8), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
    print(f"foreground = {100*fg.mean():.1f}% of the crop")
    print(f"wrote {a.out} and {pv}: the preview must show ONLY tree pixels on grey (no white/checker patches).")
    print("  pale patches left?  raise --erode or lower --bg-val;  tree pixels missing?  raise --bg-sat / --bg-val.")


def load_asset(path, base_w=1024):
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        sys.exit("asset must be an RGBA PNG made by prep-asset")
    al = rgba[..., 3].astype(np.float32) / 255
    ys, xs = np.where(al > 0.05)
    rgba, al = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1], al[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pm = np.dstack([rgba[..., :3].astype(np.float32) * al[..., None], al])        # premultiplied BGR + A
    sc = base_w / pm.shape[1]
    pm = cv2.resize(pm, (base_w, max(8, int(round(pm.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
    ay, ax = np.where(pm[..., 3] > 0.6)
    if len(ax) == 0:
        ay, ax = np.where(pm[..., 3] > 0.3)
    return pm, np.stack([ax, ay], 1).astype(np.float32)


# ----------------------------------------------------------------------------- geometry
def rng_for(seed, *keys):
    return np.random.default_rng(zlib.crc32("|".join(map(str, (seed,) + keys)).encode()))


def scaled_asset(pm, anchors, canopy_w, flip, anchor_idx):
    s = canopy_w / pm.shape[1]
    w, h = max(8, int(round(pm.shape[1] * s))), max(8, int(round(pm.shape[0] * s)))
    sc = cv2.resize(pm, (w, h), interpolation=cv2.INTER_AREA)
    ax, ay = anchors[anchor_idx] * s
    if flip:
        sc, ax = cv2.flip(sc, 1), (w - 1) - ax
    return sc, np.array([ax, ay], np.float32)


def warp_pass(sc, anchor, phi, target, wh, jitter):
    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c, -s], [s, c]], np.float32)
    t = np.asarray(target, np.float32) + np.asarray(jitter, np.float32) - R @ anchor
    M = np.hstack([R, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(sc, M, wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def eff_alpha(alphas):
    out = np.ones_like(alphas[0])
    for a in alphas:
        out *= (1 - a)
    return 1 - out


def solve_object(pm, anchors, bw, bh, target, tol, thr, rng, max_trials):
    """Search placement so that coverage inside the bbox == target +- tol. Returns (params, coverage, status, trials)."""
    best = None                                   # (abs error, params, coverage)
    size = max(bw, bh)
    center = np.array([bw / 2, bh / 2], np.float32)
    for trial in range(1, max_trials + 1):
        k = float(rng.uniform(1.2, 3.2))
        flip = bool(rng.random() < 0.5)
        phi = float(rng.uniform(-0.45, 0.45))
        n = int(rng.integers(1, 5 if target >= 50 else 4))
        ang = float(rng.uniform(0, 2 * math.pi))
        u = np.array([math.cos(ang), math.sin(ang)], np.float32)
        aidx = int(rng.integers(0, len(anchors)))
        cw = k * size
        sc, anchor = scaled_asset(pm, anchors, cw, flip, aidx)
        jit = [np.zeros(2, np.float32)] + [rng.uniform(-0.04, 0.04, 2).astype(np.float32) * cw for _ in range(n - 1)]

        def cov_at(d):
            al = [warp_pass(sc, anchor, phi, center + d * u, (bw, bh), j)[..., 3] for j in jit]
            return float((eff_alpha(al) >= thr).mean() * 100)

        params = dict(canopy_w=cw, flip=flip, phi=phi, n=n, ang=ang, aidx=aidx, jit=[j.tolist() for j in jit])
        c0 = cov_at(0.0)
        cand = [(abs(c0 - target), 0.0, c0)]
        if c0 >= target - tol and abs(c0 - target) > tol:
            lo, hi = 0.0, 0.5 * math.hypot(*sc.shape[1::-1]) + 0.5 * math.hypot(bw, bh)
            for _ in range(14):
                mid = (lo + hi) / 2
                c = cov_at(mid)
                cand.append((abs(c - target), mid, c))
                if abs(c - target) <= tol:
                    break
                lo, hi = (mid, hi) if c > target else (lo, mid)
        err, d, c = min(cand)
        p = dict(params, d=float(d))
        if best is None or err < best[0]:
            best = (err, p, c)
        if err <= tol:
            return p, c, "ok", trial
    return best[1], best[2], "missed", max_trials


def render_object(canvas, A, pm, anchors, params, bbox, margin):
    """Composite one object's foliage into canvas (float32 BGR) and cumulative alpha A, inside a tapered window."""
    H, W = canvas.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = int(math.ceil(margin * (x2 - x1))), int(math.ceil(margin * (y2 - y1)))
    rx0, ry0, rx1, ry1 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)
    xs, ys = np.arange(rx0, rx1)[None, :], np.arange(ry0, ry1)[:, None]
    dx = np.maximum(np.maximum(x1 - xs, xs - (x2 - 1)), 0) / max(margin * (x2 - x1), 1)
    dy = np.maximum(np.maximum(y1 - ys, ys - (y2 - 1)), 0) / max(margin * (y2 - y1), 1)
    w = np.clip(1 - np.hypot(dx, dy), 0, 1)
    w = (w * w * (3 - 2 * w)).astype(np.float32)
    sc, anchor = scaled_asset(pm, anchors, params["canopy_w"], params["flip"], params["aidx"])
    center = np.array([(x1 + x2) / 2 - rx0, (y1 + y2) / 2 - ry0], np.float32)
    u = np.array([math.cos(params["ang"]), math.sin(params["ang"])], np.float32)
    # solving used bbox-local coordinates; the bbox centre in region coords is `center`
    reg = canvas[ry0:ry1, rx0:rx1]
    Ar = A[ry0:ry1, rx0:rx1]
    for j in params["jit"]:
        o = warp_pass(sc, anchor, params["phi"], center + params["d"] * u, (rx1 - rx0, ry1 - ry0), j)
        a = o[..., 3] * w
        reg[:] = o[..., :3] * w[..., None] + (1 - a)[..., None] * reg
        Ar[:] = 1 - (1 - Ar) * (1 - a)


# ----------------------------------------------------------------------------- crops
def crop_square(arr, bbox, margin, S, interp, constant=False):
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    s = max(2, int(round(side)))
    x0, y0 = int(round((x1 + x2) / 2 - side / 2)), int(round((y1 + y2) / 2 - side / 2))
    pad = s
    arrp = cv2.copyMakeBorder(arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT if constant else cv2.BORDER_REFLECT_101, value=0)
    patch = arrp[y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s]
    return cv2.resize(patch, (S, S), interpolation=interp)


# ----------------------------------------------------------------------------- per-photo job
def parse_objects(xml_path, W, H):
    objs = []
    for i, o in enumerate(ET.parse(xml_path).getroot().findall("object")):
        b = o.find("bndbox")
        x1, y1, x2, y2 = [int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        objs.append(dict(idx=i, name=(o.findtext("name") or "obj").strip(), bbox=(x1, y1, x2, y2)))
    return objs


def wr(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


G = {}


def init_worker(cfg):
    G["cfg"] = cfg
    G["pm"], G["anchors"] = load_asset(cfg["asset"])


def process_photo(stem):
    cfg, pm, anchors = G["cfg"], G["pm"], G["anchors"]
    out = cfg["out"]
    ip = next((os.path.join(cfg["photos"], stem + e) for e in (".png", ".jpg", ".jpeg") if os.path.exists(os.path.join(cfg["photos"], stem + e))), None)
    img = cv2.imread(ip) if ip else None
    if img is None:
        return [], [], [f"{stem}: photo unreadable"]
    H, W = img.shape[:2]
    objs = [o for o in parse_objects(os.path.join(cfg["xml"], stem + ".xml"), W, H)
            if (o["bbox"][2] - o["bbox"][0]) >= 8 and (o["bbox"][3] - o["bbox"][1]) >= 8]
    meta, man, warn = [], [], []
    S, cm = cfg["crop_size"], cfg["crop_margin"]

    bbox_full = np.zeros((H, W), np.uint8)
    for o in objs:
        x1, y1, x2, y2 = o["bbox"]
        bbox_full[y1:y2, x1:x2] = 255
        cid = f"{stem}_obj{o['idx']}_{o['name']}"
        o["cid"] = cid
        o["max_side"] = max(x2 - x1, y2 - y1)
        o["crop_ok"] = o["max_side"] >= cfg["min_crop_side"]       # tiny signs stay in the photos but get no crop
        if not o["crop_ok"]:
            continue
        wr(f"{out}/crops/clean/{cid}.png", crop_square(img, o["bbox"], cm, S, cv2.INTER_AREA))
        bm = np.zeros((H, W), np.uint8); bm[y1:y2, x1:x2] = 255
        wr(f"{out}/crops/bbox/{cid}.png", crop_square(bm, o["bbox"], cm, S, cv2.INTER_NEAREST, True))
    wr(f"{out}/photos/bbox/{stem}.png", bbox_full)
    wr(f"{out}/photos/clean/{stem}.png", img)

    for lv in cfg["levels"]:
        canvas = img.astype(np.float32).copy()
        A = np.zeros((H, W), np.float32)
        solved = {}
        for o in objs:
            bw, bh = o["bbox"][2] - o["bbox"][0], o["bbox"][3] - o["bbox"][1]
            rng = rng_for(cfg["seed"], stem, o["idx"], lv)
            p, c, st, tr = solve_object(pm, anchors, bw, bh, lv, cfg["tol"], cfg["alpha_thr"], rng, cfg["max_trials"])
            render_object(canvas, A, pm, anchors, p, o["bbox"], cfg["window_margin"])
            solved[o["idx"]] = (p, c, st, tr)
        occ_img = np.clip(canvas, 0, 255).astype(np.uint8)
        occ = (((A >= cfg["alpha_thr"]) & (bbox_full > 0)) * 255).astype(np.uint8)   # tree pixels ON the sign boxes only
        vis = np.zeros((H, W), np.uint8)
        for o in objs:
            x1, y1, x2, y2 = o["bbox"]
            vis[y1:y2, x1:x2] = 255 - occ[y1:y2, x1:x2]
        wr(f"{out}/photos/occluded/{lv}/{stem}.png", occ_img)
        wr(f"{out}/photos/occ_mask/{lv}/{stem}.png", occ)
        wr(f"{out}/photos/visible_mask/{lv}/{stem}.png", vis)
        man.append(dict(kind="photo", stem=stem, level=lv,
                        clean_path=f"photos/clean/{stem}.png", occ_path=f"photos/occluded/{lv}/{stem}.png",
                        mask_path=f"photos/occ_mask/{lv}/{stem}.png", visible_path=f"photos/visible_mask/{lv}/{stem}.png",
                        bbox_path=f"photos/bbox/{stem}.png", n_objects=len(objs)))
        for o in objs:
            x1, y1, x2, y2 = o["bbox"]
            cov_final = float((occ[y1:y2, x1:x2] > 0).mean() * 100)
            p, c, st, tr = solved[o["idx"]]
            status = st if abs(cov_final - lv) <= cfg["tol"] + 1.0 else ("spill" if st == "ok" else st)
            cid = o["cid"]
            if o["crop_ok"]:
                wr(f"{out}/crops/occluded/{lv}/{cid}.png", crop_square(occ_img, o["bbox"], cm, S, cv2.INTER_AREA))
                om = np.zeros((H, W), np.uint8); om[y1:y2, x1:x2] = occ[y1:y2, x1:x2]       # this sign's own box only
                wr(f"{out}/crops/occ_mask/{lv}/{cid}.png", crop_square(om, o["bbox"], cm, S, cv2.INTER_NEAREST, True))
                vm = np.zeros((H, W), np.uint8); vm[y1:y2, x1:x2] = vis[y1:y2, x1:x2]
                wr(f"{out}/crops/visible_mask/{lv}/{cid}.png", crop_square(vm, o["bbox"], cm, S, cv2.INTER_NEAREST, True))
            meta.append(dict(photo=stem, obj_idx=o["idx"], category=o["name"], level=lv, bbox=f"{x1},{y1},{x2},{y2}",
                             coverage_solved=round(c, 2), coverage_final=round(cov_final, 2), status=status, trials=tr,
                             n_passes=p["n"], canopy_scale=round(p["canopy_w"] / max(x2 - x1, y2 - y1), 2),
                             seed=cfg["seed"], max_side=o["max_side"], crop=int(o["crop_ok"])))
            if o["crop_ok"]:
              man.append(dict(kind="crop", image_id=cid, photo=stem, obj_idx=o["idx"], category=o["name"], occ_level=lv,
                              clean_path=f"crops/clean/{cid}.png", occ_path=f"crops/occluded/{lv}/{cid}.png",
                              mask_path=f"crops/occ_mask/{lv}/{cid}.png", visible_path=f"crops/visible_mask/{lv}/{cid}.png",
                              bbox_path=f"crops/bbox/{cid}.png", coverage_bbox=round(cov_final, 2), status=status))
    return meta, man, warn


# ----------------------------------------------------------------------------- generate
def cmd_generate(a):
    for label, path in (("--split", a.split), ("--asset", a.asset)):
        if path and not os.path.exists(path):
            sys.exit(f"{label} file not found: {path}  (run from the folder that contains it, or fix the path)")
    for label, path in (("--photos", a.photos), ("--xml", a.xml)):
        if not os.path.isdir(path):
            sys.exit(f"{label} folder not found: {path}")
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(a.xml) if f.endswith(".xml"))
    if a.limit:
        stems = stems[:a.limit]
    cfg = dict(photos=a.photos, xml=a.xml, asset=a.asset, out=a.out, levels=a.levels, tol=a.tol, seed=a.seed,
               alpha_thr=a.alpha_thr, max_trials=a.max_trials, window_margin=a.window_margin,
               crop_size=a.crop_size, crop_margin=a.crop_margin, min_crop_side=a.min_crop_side)
    os.makedirs(a.out, exist_ok=True)
    cfg["asset_sha1"] = hashlib.sha1(open(a.asset, "rb").read()).hexdigest()
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    meta, man, warns = [], [], []
    with Pool(a.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        for i, (m, mn, w) in enumerate(pool.imap_unordered(process_photo, stems), 1):
            meta += m; man += mn; warns += w
            if i % 25 == 0 or i == len(stems):
                print(f"  {i}/{len(stems)} photos", flush=True)
    meta.sort(key=lambda r: (r["level"], r["photo"], r["obj_idx"]))
    with open(f"{a.out}/metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)

    # a sign that misses (or spills) at ANY level is dropped from the crop manifest at ALL levels,
    # so every level is evaluated on exactly the same set of crops
    bad = {(r["photo"], r["obj_idx"]) for r in meta if r["status"] != "ok"}
    keep = (lambda r: True) if a.keep_misses else (lambda r: (r["photo"], r["obj_idx"]) not in bad)
    split_of = {}
    if a.split:
        sp = json.load(open(a.split))
        for part in ("train", "val", "test"):
            for r in sp.get(part, []):
                split_of[r.get("stem", r.get("image_id"))] = part
    for kind, name in (("photo", "manifest_photos.json"), ("crop", "manifest_crops.json")):
        recs = [r for r in man if r["kind"] == kind]
        if kind == "photo":      # a photo-level sample is dropped only if ALL its objects missed at that level
            miss_all = {}
            for r in meta:
                miss_all.setdefault((r["photo"], r["level"]), []).append(r["status"] != "ok")
            recs = [r for r in recs if a.keep_misses or not all(miss_all.get((r["stem"], r["level"]), [False]))]
        else:
            recs = [r for r in recs if keep(r)]
        parts = {"train": [], "val": [], "test": []} if split_of else {"all": []}
        for r in recs:
            key = split_of.get(r.get("stem", r.get("photo")), "unassigned") if split_of else "all"
            parts.setdefault(key, []).append(r)
        json.dump(parts, open(f"{a.out}/{name}", "w"), indent=1)
        print(f"{name}: " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))

    print("\nlevel  objects   ok%   mean|err|  p95|err|  missed  spill")
    for lv in a.levels:
        r = [x for x in meta if x["level"] == lv]
        if not r: continue
        e = np.array([abs(x["coverage_final"] - lv) for x in r])
        print(f"{lv:5d} {len(r):8d} {100*np.mean([x['status']=='ok' for x in r]):5.1f} {e.mean():10.2f} "
              f"{np.percentile(e,95):9.2f} {sum(x['status']=='missed' for x in r):7d} {sum(x['status']=='spill' for x in r):6d}")
    for w in warns[:10]:
        print("WARNING", w)
    print(f"\noutputs in {a.out}/  (photos/, crops/, metadata.csv, manifest_*.json, config.json)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep-asset")
    p.add_argument("--asset", required=True); p.add_argument("--out", default="occluder_rgba.png")
    p.add_argument("--tree-w", type=int, default=2400); p.add_argument("--tree-h", type=int, default=1400)
    p.add_argument("--matte-offset", type=int, default=172)
    p.add_argument("--alpha-source", choices=["rgb", "matte", "both"], default="rgb",
                   help="rgb = only the tree's own pixels (default); matte = right-half matte; both = intersection")
    p.add_argument("--fg-mode", choices=["tree", "leaves"], default="tree", help="leaves = green/yellow foliage only")
    p.add_argument("--bg-sat", type=int, default=30); p.add_argument("--bg-val", type=int, default=170)
    p.add_argument("--erode", type=int, default=1)
    g = sub.add_parser("generate")
    g.add_argument("--photos", required=True); g.add_argument("--xml", required=True)
    g.add_argument("--asset", required=True); g.add_argument("--out", default="occ_dataset")
    g.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    g.add_argument("--tol", type=float, default=2.0, help="allowed |coverage - level| in percentage points")
    g.add_argument("--alpha-thr", type=float, default=0.5)
    g.add_argument("--max-trials", type=int, default=300)
    g.add_argument("--window-margin", type=float, default=0.0, help="0 = foliage only inside the sign box (masks then equal the visible foliage); >0 lets foliage extend beyond the box (masks stay box-only)")
    g.add_argument("--min-crop-side", type=int, default=32, help="signs whose longer box side is below this many pixels are occluded in the photos but get no crop (they would be blurry upsamples)")
    g.add_argument("--crop-size", type=int, default=256); g.add_argument("--crop-margin", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=2026); g.add_argument("--split", default=None)
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    g.add_argument("--keep-misses", action="store_true"); g.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cmd_prep(a) if a.cmd == "prep-asset" else cmd_generate(a)


if __name__ == "__main__":
    main()
