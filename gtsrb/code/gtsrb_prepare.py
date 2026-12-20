"""
gtsrb_prepare.py - turn GTSRB into the input format of occlusion_generator.py (photos + VOC xml + split json).

WHY THIS STEP EXISTS
  * GTSRB images are already tight sign crops (15-250 px).  They are upscaled first (cubic) so the sign's longer ROI
    side is --target-roi px (default 160); the tree is then rendered on the upscaled image, so its edges are as
    sharp as in the road photos.  (Occluding a 40 px image and upsampling afterwards would give blurry blobs.)
  * Box: by default the WHOLE image is the sign box (--bbox whole; GTSRB images are already sign crops).  --bbox roi uses the
    Roi.X1..Y2 columns instead.  Coverage is measured inside the box, exactly as for the road photos.
  * LEAKAGE: each physical sign appears in ~30 frames (a "track": file 00020_00005_00012.png = class 20, track 5, frame 12).
    Train and validation are split BY TRACK (stratified by class), so no physical sign is in both.
    The official GTSRB Test set (different physical signs) is the test split.
  * Subsampling keeps the job small: --frames-per-track frames per track (evenly spaced) and --test-max test images
    (stratified by class; 0 = all 12,630).

Usage (folder with Train/, Test/, Train.csv, Test.csv, Meta/):
  python gtsrb_prepare.py --gtsrb-root . --out gtsrb_prep
  python occlusion_generator.py generate --photos gtsrb_prep/photos --xml gtsrb_prep/xml --asset occluder_rgba.png \
         --out occ_gtsrb --split gtsrb_prep/gtsrb_split.json --seed 2026
"""
import argparse, csv, json, os, random, re, sys
from collections import defaultdict
import cv2

TRACK = re.compile(r"(\d{5})_(\d{5})_(\d{2,5})\.\w+$")


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} is empty")
    low = {k.lower(): k for k in rows[0]}
    miss = [n for n in ("classid", "path") if n not in low]
    if miss:
        sys.exit(f"{path}: missing columns {miss}; found {list(rows[0])}")
    roi = all(n in low for n in ("roi.x1", "roi.y1", "roi.x2", "roi.y2"))
    g = lambda r, n: int(r[low[n]]) if roi else 0
    return [dict(x1=g(r, "roi.x1"), y1=g(r, "roi.y1"), x2=g(r, "roi.x2"), y2=g(r, "roi.y2"),
                 cls=int(r[low["classid"]]), path=r[low["path"]].replace("\\", "/")) for r in rows]


def write_one(root, out, stem, r, target, bbox_mode="whole"):
    img = cv2.imread(os.path.join(root, r["path"]))
    if img is None:
        return False
    H, W = img.shape[:2]
    if bbox_mode == "roi":
        x1, y1 = max(0, r["x1"]), max(0, r["y1"])
        x2, y2 = min(W, r["x2"] + 1), min(H, r["y2"] + 1)      # GTSRB ROI corners are inclusive
    else:
        x1, y1, x2, y2 = 0, 0, W, H                              # the image is already a sign crop: the whole image is the box
    side = max(x2 - x1, y2 - y1)
    if side < 8:
        return False
    s = target / side
    img = cv2.resize(img, (max(2, round(W * s)), max(2, round(H * s))), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    H2, W2 = img.shape[:2]
    bx1, by1, bx2, by2 = [int(round(v * s)) for v in (x1, y1, x2, y2)]
    bx2, by2 = min(W2, bx2), min(H2, by2)
    cv2.imwrite(os.path.join(out, "photos", stem + ".png"), img)
    with open(os.path.join(out, "xml", stem + ".xml"), "w") as f:
        f.write(f"<annotation><filename>{stem}.png</filename><size><width>{W2}</width><height>{H2}</height><depth>3</depth></size>"
                f"<object><name>c{r['cls']:02d}</name><bndbox><xmin>{bx1}</xmin><ymin>{by1}</ymin><xmax>{bx2}</xmax><ymax>{by2}</ymax></bndbox></object></annotation>")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtsrb-root", required=True)
    ap.add_argument("--out", default=None, help="default: <gtsrb-root>/occ_exp/gtsrb_prep")
    ap.add_argument("--frames-per-track", type=int, default=5)
    ap.add_argument("--test-max", type=int, default=2500, help="0 = use the whole official test set")
    ap.add_argument("--val-frac", type=float, default=0.12, help="share of tracks per class used for validation")
    ap.add_argument("--target-roi", type=int, default=160, help="longer side of the sign box after upscaling (px)")
    ap.add_argument("--bbox", choices=["whole", "roi"], default="whole", help="whole = the whole image is the sign box (default); roi = use Roi.X1..Y2 from the CSV")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.gtsrb_root, "occ_exp", "gtsrb_prep")
    rng = random.Random(a.seed)
    for d in ("photos", "xml"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    tcsv = os.path.join(a.gtsrb_root, "Train.csv")
    if os.path.exists(tcsv):
        train = read_csv(tcsv)
    else:                                   # no CSV: class = folder name (Train/<class>/<image>)
        train = []
        for c in sorted(os.listdir(os.path.join(a.gtsrb_root, "Train")), key=lambda x: (len(x), x)):
            d = os.path.join(a.gtsrb_root, "Train", c)
            if os.path.isdir(d) and c.isdigit():
                train += [dict(x1=0, y1=0, x2=0, y2=0, cls=int(c), path=f"Train/{c}/{f}") for f in sorted(os.listdir(d))
                          if f.lower().endswith((".png", ".jpg", ".jpeg", ".ppm"))]
    test = read_csv(os.path.join(a.gtsrb_root, "Test.csv"))     # the Test folder is flat: its labels are only in Test.csv

    tracks = defaultdict(list)                                  # (class, track) -> rows
    for r in train:
        m = TRACK.search(r["path"])
        if not m:
            sys.exit(f"cannot read track id from {r['path']} (expected CCCCC_TTTTT_FFFFF.png)")
        tracks[(int(m.group(1)), int(m.group(2)))].append((int(m.group(3)), r))
    by_class = defaultdict(list)
    for (c, t) in tracks:
        by_class[c].append(t)
    part_of = {}
    for c, ts in sorted(by_class.items()):
        ts = sorted(ts); rng.shuffle(ts)
        nv = max(1, round(a.val_frac * len(ts))) if len(ts) >= 3 else 0
        for i, t in enumerate(ts):
            part_of[(c, t)] = "val" if i < nv else "train"

    split = {"train": [], "val": [], "test": []}
    for (c, t), items in sorted(tracks.items()):
        items.sort(key=lambda x: x[0])
        k = min(a.frames_per_track, len(items))
        idx = sorted({round(i * (len(items) - 1) / max(1, k - 1)) for i in range(k)}) if k > 1 else [len(items) // 2]
        for i in idx:
            fr, r = items[i]
            stem = f"tr_{c:02d}_{t:05d}_{fr:02d}"
            if write_one(a.gtsrb_root, a.out, stem, r, a.target_roi, a.bbox):
                split[part_of[(c, t)]].append(dict(stem=stem, class_id=c, track=f"{c:02d}_{t:05d}"))

    tcls = defaultdict(list)
    for i, r in enumerate(test):
        tcls[r["cls"]].append((i, r))
    if a.test_max and a.test_max < len(test):
        chosen = []
        for c, items in sorted(tcls.items()):
            rng.shuffle(items)
            chosen += items[:max(1, round(a.test_max * len(items) / len(test)))]
        chosen.sort(key=lambda x: x[0])
    else:
        chosen = [x for items in tcls.values() for x in items]; chosen.sort(key=lambda x: x[0])
    for i, r in chosen:
        stem = f"te_{i:05d}"
        if write_one(a.gtsrb_root, a.out, stem, r, a.target_roi, a.bbox):
            split["test"].append(dict(stem=stem, class_id=r["cls"], track="test"))

    tr_tracks = {s["track"] for s in split["train"]}; va_tracks = {s["track"] for s in split["val"]}
    assert not (tr_tracks & va_tracks), "track leakage between train and val"
    split["info"] = dict(description="GTSRB: train/val split by physical-sign track, stratified by class; test = official GTSRB test set (subsampled)",
                         seed=a.seed, frames_per_track=a.frames_per_track, val_frac=a.val_frac, test_max=a.test_max, target_roi=a.target_roi, bbox=a.bbox)
    json.dump(split, open(os.path.join(a.out, "gtsrb_split.json"), "w"), indent=1)

    print(f"{'part':6s}{'images':>8s}{'tracks':>8s}{'classes':>9s}")
    for p in ("train", "val", "test"):
        print(f"{p:6s}{len(split[p]):8d}{len({s['track'] for s in split[p]}):8d}{len({s['class_id'] for s in split[p]}):9d}")
    miss = [c for c in range(43) if not any(s["class_id"] == c for s in split["test"])]
    print("no track appears in both train and val: OK" + (f" | classes missing from test: {miss}" if miss else ""))
    print(f"wrote {a.out}/photos, {a.out}/xml, {a.out}/gtsrb_split.json")


if __name__ == "__main__":
    main()
