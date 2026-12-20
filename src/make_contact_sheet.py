#!/usr/bin/env python3
"""
make_contact_sheet.py - one picture to eyeball the generated dataset.

  python make_contact_sheet.py --root occ_dataset --n 3 --out contact_sheet.png
  python make_contact_sheet.py --root occ_dataset --photo road113 --out photo_sheet.png

Crop sheet: for each of N random signs, three rows (occluded crop / occlusion mask / visible-sign mask)
            and nine columns (clean, 10% ... 80%).
Photo sheet: the whole photo at 20/50/80% with its occlusion mask below.
"""
import argparse, csv, os, random
import numpy as np, cv2


def rd(p, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(p, flag)
    if im is None:
        raise SystemExit(f"missing file: {p}")
    return im


def label(img, text):
    out = img.copy()
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--photo", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default="contact_sheet.png")
    a = ap.parse_args()
    S, R = a.size, a.root

    if a.photo:
        lv = (20, 50, 80)
        ims = [label(rd(f"{R}/photos/occluded/{l}/{a.photo}.png"), f"{l}%") for l in lv]
        mk = [rd(f"{R}/photos/occ_mask/{l}/{a.photo}.png") for l in lv]
        h = min(i.shape[0] for i in ims + mk); w = min(i.shape[1] for i in ims + mk)
        cut = lambda L: np.hstack([cv2.resize(i, (w, h)) for i in L])
        cv2.imwrite(a.out, np.vstack([cut(ims), cut(mk)]))
        print("wrote", a.out)
        return

    rows = list(csv.DictReader(open(f"{R}/metadata.csv")))
    objs = sorted({(r["photo"], r["obj_idx"], r["category"]) for r in rows if r.get("crop", "1") == "1"})
    random.Random(a.seed).shuffle(objs)
    sheet = []
    for ph, oi, cat in objs[:a.n]:
        cid = f"{ph}_obj{oi}_{cat}"
        z = np.zeros((S, S, 3), np.uint8)
        r1 = [label(cv2.resize(rd(f"{R}/crops/clean/{cid}.png"), (S, S)), f"{cid[:18]} clean")]
        r2 = [cv2.resize(rd(f"{R}/crops/bbox/{cid}.png"), (S, S), interpolation=cv2.INTER_NEAREST)]
        r3 = [z]
        for l in range(10, 90, 10):
            r1.append(label(cv2.resize(rd(f"{R}/crops/occluded/{l}/{cid}.png"), (S, S)), f"{l}%"))
            r2.append(cv2.resize(rd(f"{R}/crops/occ_mask/{l}/{cid}.png"), (S, S), interpolation=cv2.INTER_NEAREST))
            r3.append(cv2.resize(rd(f"{R}/crops/visible_mask/{l}/{cid}.png"), (S, S), interpolation=cv2.INTER_NEAREST))
        sheet += [np.hstack(r1), np.hstack(r2), np.hstack(r3)]
    cv2.imwrite(a.out, np.vstack(sheet))
    print("wrote", a.out, "(rows per sign: occluded / occlusion mask [first cell = box] / visible-sign mask)")


if __name__ == "__main__":
    main()
