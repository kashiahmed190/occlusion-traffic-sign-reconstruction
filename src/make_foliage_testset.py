#!/usr/bin/env python
"""Build UNSEEN-foliage test sets: procedurally drawn leaves/needles/grass, never used in training.

Same protocol as make_patch_testset.py: same test photos, same (stem, level) records, same sign boxes;
only the occluder changes. One dataset root per style:

  broad   dark-green broad leaves with midrib and veins        (different shape and colour from the training foliage)
  maple   five-lobed leaves in autumn colours (red/orange/brown/yellow)
  needle  conifer needles on a twig, dark green
  grass   curved grass blades, fresh green
  mixed   a random mix of the four above in every image

For every record: every ground-truth sign box gets leaves drawn at random positions until the share of the
BOX area covered reaches level % (the last leaf may overshoot by a few points; the achieved share is written
to coverage.csv). Levels are nominal box coverage, not sign-pixel coverage.

Output per style S:  <out-root>/occ_foliage_S/{occluded,occ_mask}/<stem>_L<level>.png, manifest_photos.json, coverage.csv
Evaluate with the unchanged scripts, e.g.
  python full_pipeline.py evaluate --split test --data-root occ_foliage_broad --manifest occ_foliage_broad/manifest_photos.json ...
  python diag_patch_stages.py --manifest occ_foliage_broad/manifest_photos.json --data-root occ_foliage_broad --tag foliage_broad
Also: --preview writes preview_foliage_styles.png (an ILLUSTRATION on a drawn dummy sign, not your data).
"""
import argparse, csv, json, os, zlib
import numpy as np, cv2
import pipeline_utils as U

STYLES = ["broad", "maple", "needle", "grass"]
GREENS = [(35, 95, 30), (45, 120, 40), (30, 80, 25), (55, 130, 60)]                # BGR, darker than the training foliage
AUTUMN = [(30, 40, 200), (20, 120, 230), (30, 70, 130), (40, 190, 220), (25, 90, 180)]
FRESH = [(60, 190, 70), (50, 160, 40), (80, 200, 110)]


def jitter(c, rng, a=18):
    return tuple(int(np.clip(v + rng.integers(-a, a + 1), 0, 255)) for v in c)


def tile_broad(L, rng):
    W = max(int(L * rng.uniform(0.28, 0.42)), 3)
    h, w = 2 * W + 6, L + 8
    col = np.zeros((h, w, 3), np.uint8); a = np.zeros((h, w), np.uint8)
    t = np.linspace(0, 1, 24)
    hw = W * np.sin(np.pi * t) ** 0.8 * (1 - 0.25 * t)
    cy = h // 2; xs = 4 + t * L
    poly = np.concatenate([np.stack([xs, cy - hw], 1), np.stack([xs, cy + hw], 1)[::-1]]).astype(np.int32)
    base = jitter(GREENS[rng.integers(len(GREENS))], rng)
    cv2.fillPoly(col, [poly], base, cv2.LINE_AA); cv2.fillPoly(a, [poly], 255, cv2.LINE_AA)
    light = tuple(min(255, int(v * 1.35)) for v in base); dark = tuple(int(v * 0.7) for v in base)
    cv2.polylines(col, [poly], True, dark, 1, cv2.LINE_AA)
    cv2.line(col, (4, cy), (4 + L, cy), light, max(1, L // 40), cv2.LINE_AA)
    for k in range(1, 6):
        x = int(4 + L * k / 6.5); dy = int(W * 0.8 * np.sin(np.pi * k / 6.5))
        cv2.line(col, (x, cy), (x + L // 10, cy - dy), light, 1, cv2.LINE_AA); cv2.line(col, (x, cy), (x + L // 10, cy + dy), light, 1, cv2.LINE_AA)
    return col, a


def tile_maple(L, rng):
    R = max(L // 2, 4); h = w = 2 * R + 8
    col = np.zeros((h, w, 3), np.uint8); a = np.zeros((h, w), np.uint8)
    pts = []
    for k in range(20):
        th = 2 * np.pi * k / 20 + rng.uniform(-0.05, 0.05)
        r = R * (1.0 if k % 4 == 0 else (0.45 if k % 2 == 1 else 0.7)) * rng.uniform(0.9, 1.05)
        pts.append((R + 4 + r * np.cos(th), R + 4 + r * np.sin(th)))
    poly = np.array(pts, np.int32)
    base = jitter(AUTUMN[rng.integers(len(AUTUMN))], rng, 15)
    cv2.fillPoly(col, [poly], base, cv2.LINE_AA); cv2.fillPoly(a, [poly], 255, cv2.LINE_AA)
    dark = tuple(int(v * 0.65) for v in base)
    cv2.polylines(col, [poly], True, dark, 1, cv2.LINE_AA)
    for k in range(0, 20, 4):
        th = 2 * np.pi * k / 20
        cv2.line(col, (R + 4, R + 4), (int(R + 4 + 0.8 * R * np.cos(th)), int(R + 4 + 0.8 * R * np.sin(th))), dark, 1, cv2.LINE_AA)
    return col, a


def tile_needle(L, rng):
    h, w = L + 8, L + 8
    col = np.zeros((h, w, 3), np.uint8); a = np.zeros((h, w), np.uint8)
    base = jitter(GREENS[rng.integers(len(GREENS))], rng, 12)
    th = max(1, L // 28)
    cv2.line(col, (4, h // 2), (w - 4, h // 2), (30, 60, 90), th + 1, cv2.LINE_AA); cv2.line(a, (4, h // 2), (w - 4, h // 2), 255, th + 1, cv2.LINE_AA)
    for k in range(int(L / 3)):
        x = int(4 + (w - 8) * k / max(L / 3, 1)); ang = rng.uniform(0.5, 1.1) * rng.choice([-1, 1]); ln = L * rng.uniform(0.2, 0.4)
        p2 = (int(x + ln * np.sin(abs(ang)) * 0.6), int(h // 2 + ln * np.sin(ang)))
        cv2.line(col, (x, h // 2), p2, jitter(base, rng, 10), th, cv2.LINE_AA); cv2.line(a, (x, h // 2), p2, 255, th, cv2.LINE_AA)
    return col, a


def tile_grass(L, rng):
    h, w = L + 8, L + 8
    col = np.zeros((h, w, 3), np.uint8); a = np.zeros((h, w), np.uint8)
    base = jitter(FRESH[rng.integers(len(FRESH))], rng, 12)
    for k in range(rng.integers(5, 9)):
        x0 = w // 2 + rng.integers(-L // 8, L // 8 + 1); bend = rng.uniform(-0.35, 0.35) * L; ln = L * rng.uniform(0.7, 1.0)
        s = np.linspace(0, 1, 16)
        cx = x0 + bend * s ** 2; cy = (h - 4) - ln * s; wd = np.maximum(L / 14 * (1 - s), 0.4)
        left = np.stack([cx - wd, cy], 1); right = np.stack([cx + wd, cy], 1)[::-1]
        poly = np.concatenate([left, right]).astype(np.int32)
        c = jitter(base, rng, 12)
        cv2.fillPoly(col, [poly], c, cv2.LINE_AA); cv2.fillPoly(a, [poly], 255, cv2.LINE_AA)
    return col, a


TILES = {"broad": tile_broad, "maple": tile_maple, "needle": tile_needle, "grass": tile_grass}


def rotate(col, a, ang):
    h, w = a.shape; d = int(np.ceil(np.hypot(h, w)))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0); M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
    return cv2.warpAffine(col, M, (d, d), flags=cv2.INTER_LINEAR), cv2.warpAffine(a, M, (d, d), flags=cv2.INTER_LINEAR)


def paste(img, mask, col, a, cx, cy):
    H, W = a.shape[0], a.shape[1]; hh, ww = img.shape[:2]
    x0, y0 = int(cx - W / 2), int(cy - H / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(ww, x0 + W), min(hh, y0 + H)
    if xb <= xa or yb <= ya:
        return
    al = a[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)[:, :, None] / 255.0
    c = col[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)
    reg = img[ya:yb, xa:xb].astype(np.float32)
    img[ya:yb, xa:xb] = np.clip(al * c + (1 - al) * reg, 0, 255).astype(np.uint8)
    mask[ya:yb, xa:xb] |= (a[ya - y0:yb - y0, xa - x0:xb - x0] > 127)


def foliage_on_box(img, mask, box, frac, style, rng):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw, bh = x2 - x1, y2 - y1
    inbox = np.zeros(mask.shape, bool); inbox[y1:y2, x1:x2] = True
    target = frac * bw * bh
    for _ in range(600):
        cov = (mask & inbox).sum()
        if cov >= target:
            break
        st = style if style != "mixed" else STYLES[rng.integers(4)]
        remain = 1 - cov / max(target, 1)
        L = int(max(10, min(bw, bh) * rng.uniform(0.3, 0.65) * (0.45 + 0.55 * remain)))
        col, a = TILES[st](L, rng); col, a = rotate(col, a, rng.uniform(0, 360))
        best = None
        for _ in range(12):                                                   # prefer a still-uncovered spot
            cx, cy = rng.uniform(x1, x2), rng.uniform(y1, y2)
            if best is None or not mask[int(cy), int(cx)]:
                best = (cx, cy)
                if not mask[int(cy), int(cx)]:
                    break
        paste(img, mask, col, a, *best)
    return float((mask & inbox).sum() / max(bw * bh, 1))


def preview(path, styles):
    rows = []
    for st in styles:
        tiles = []
        for L in (20, 40, 60, 80):
            img = np.full((220, 220, 3), 150, np.uint8)
            pts = np.array([[70 + 40 * np.cos(np.pi / 8 + k * np.pi / 4), 110 + 40 * np.sin(np.pi / 8 + k * np.pi / 4)] for k in range(8)] +
                           [], np.int32)
            cv2.fillPoly(img, [pts * 1 + np.array([40, 0])], (40, 40, 200), cv2.LINE_AA)
            cv2.putText(img, "STOP", (82, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            m = np.zeros(img.shape[:2], bool); rng = np.random.default_rng(L)
            foliage_on_box(img, m, (70, 70, 150, 150), L / 100, st, rng)
            cv2.rectangle(img, (70, 70), (150, 150), (255, 255, 0), 1)
            cv2.putText(img, f"{st} {L}%", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="occ_dataset"); ap.add_argument("--manifest", default=None)
    ap.add_argument("--xml", default="e"); ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--styles", nargs="+", default=["broad", "maple", "needle", "grass"], help=f"{STYLES + ['mixed']}")
    ap.add_argument("--out-root", default="."); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    if a.preview:
        preview("preview_foliage_styles.png", STYLES); print("wrote preview_foliage_styles.png"); return
    for s in a.styles:
        if s not in STYLES + ["mixed"]:
            raise SystemExit(f"unknown style {s}")
    man = json.load(open(a.manifest or os.path.join(a.data_root, "manifest_photos.json")))[a.split]
    stems = sorted({r["stem"] for r in man})
    if a.limit:
        stems = stems[:a.limit]
    keep = set(stems); recs = [r for r in man if r["stem"] in keep]; root_abs = os.path.abspath(a.data_root)
    for st in a.styles:
        root = os.path.join(a.out_root, f"occ_foliage_{st}")
        os.makedirs(os.path.join(root, "occluded"), exist_ok=True); os.makedirs(os.path.join(root, "occ_mask"), exist_ok=True)
        new = {a.split: []}; cov_rows = []
        for r in recs:
            stem, L = r["stem"], int(r["level"])
            clean_p = os.path.join(root_abs, r["clean_path"]); img = cv2.imread(clean_p, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"cannot read {clean_p}")
            H, W = img.shape[:2]
            boxes = [o[1:] for o in U.parse_voc(os.path.join(a.xml, stem + ".xml"), W, H) if o[0] in U.CLASSES]
            rng = np.random.default_rng(zlib.crc32(f"{a.seed}/{st}/{stem}/{L}".encode()))
            mask = np.zeros((H, W), bool); out = img.copy()
            for k, b in enumerate(boxes):
                c = foliage_on_box(out, mask, b, L / 100.0, st, rng); cov_rows.append((stem, L, k, round(c, 4)))
            name = f"{stem}_L{L}.png"
            cv2.imwrite(os.path.join(root, "occluded", name), out); cv2.imwrite(os.path.join(root, "occ_mask", name), mask.astype(np.uint8) * 255)
            rr = dict(r); rr["occ_path"] = os.path.join("occluded", name); rr["mask_path"] = os.path.join("occ_mask", name); rr["clean_path"] = clean_p
            new[a.split].append(rr)
        json.dump(new, open(os.path.join(root, "manifest_photos.json"), "w"))
        with open(os.path.join(root, "coverage.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["stem", "level", "box", "box_share"]); w.writerows(cov_rows)
        ach = np.array([c[3] for c in cov_rows]); lv = np.array([c[1] for c in cov_rows]) / 100.0
        print(f"{st:7s}: {len(new[a.split])} images -> {root} | achieved box share minus nominal: mean {np.mean(ach - lv) * 100:+.1f} pp")


if __name__ == "__main__":
    main()
