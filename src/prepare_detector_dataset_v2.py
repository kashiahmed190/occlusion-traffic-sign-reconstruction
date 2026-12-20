"""
prepare_detector_dataset_v2.py
==============================
Builds the sign-detector training data from the NEW photo-level split (occ_dataset/manifest_photos.json).

Why a new script: the earlier detector data came from the old split and used clean photos only. Here
  * only TRAIN and VAL photos are used (the test photos never enter detector training),
  * each photo appears as the clean image AND at every occlusion level, with the same XML boxes, so the first-pass
    detector sees occluded signs during training.

Output
    yolo_dataset_v2/images/{train,val}/<stem>_L<level>.png    (symlinks; use --copy to copy)
    yolo_dataset_v2/labels/{train,val}/<stem>_L<level>.txt
    yolo_dataset_v2/data.yaml
    frcnn_manifest_v2_train.json, frcnn_manifest_v2_val.json   ({image_path, boxes, labels(1..4)})

Usage
    python prepare_detector_dataset_v2.py --xml e
    python prepare_detector_dataset_v2.py --xml e --levels 0 20 40 60 80      # fewer images (0 = clean)
"""
import os, json, shutil, argparse
import cv2
import pipeline_utils as U

CLASSES = U.CLASSES
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="occ_dataset")
    ap.add_argument("--manifest", default=None, help="default: <data-root>/manifest_photos.json")
    ap.add_argument("--xml", default="e", help="folder with the 877 Pascal VOC xml files")
    ap.add_argument("--out", default="yolo_dataset_v2")
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 10, 20, 30, 40, 50, 60, 70, 80],
                    help="occlusion levels to include; 0 means the clean photo")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    a = ap.parse_args()

    manifest = a.manifest or os.path.join(a.data_root, "manifest_photos.json")
    split = json.load(open(manifest))
    stems = {p: {r["stem"] for r in split[p]} for p in ("train", "val", "test")}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if stems[x] & stems[y]:
            raise RuntimeError(f"LEAKAGE: photos shared between {x} and {y}")
    print({p: len(s) for p, s in stems.items()}, "photos per split (test is NOT written)")

    frcnn = {"train": [], "val": []}
    for part in ("train", "val"):
        img_dir, lbl_dir = (os.path.join(a.out, k, part) for k in ("images", "labels"))
        os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)
        entries = [r for r in split[part]]
        by_stem = {}
        for r in entries:
            by_stem.setdefault(r["stem"], {})[int(r["level"])] = r
        n_img = n_obj = n_skip = 0
        for stem, lv in sorted(by_stem.items()):
            xml = os.path.join(a.xml, stem + ".xml")
            any_r = next(iter(lv.values()))
            clean = os.path.join(a.data_root, any_r["clean_path"])
            img = cv2.imread(clean)
            if img is None:
                n_skip += 1; continue
            H, W = img.shape[:2]
            objs = [o for o in U.parse_voc(xml, W, H) if o[0] in CLASS_TO_ID]
            if not objs:
                n_skip += 1; continue
            lines = []
            for c, x1, y1, x2, y2 in objs:
                lines.append(f"{CLASS_TO_ID[c]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            boxes = [[x1, y1, x2, y2] for _, x1, y1, x2, y2 in objs]; labels = [CLASS_TO_ID[c] + 1 for c, *_ in objs]
            for L in a.levels:
                if L == 0:
                    src = clean
                elif L in lv:
                    src = os.path.join(a.data_root, lv[L]["occ_path"])
                else:
                    continue                                 # that level was dropped for this photo (all objects missed)
                name = f"{stem}_L{L}"
                dst = os.path.join(img_dir, name + ".png")
                if os.path.lexists(dst):
                    os.remove(dst)
                (shutil.copyfile if a.copy else os.symlink)(os.path.abspath(src), dst)
                open(os.path.join(lbl_dir, name + ".txt"), "w").write("\n".join(lines) + "\n")
                frcnn[part].append({"image_path": os.path.abspath(src), "boxes": boxes, "labels": labels})
                n_img += 1; n_obj += len(objs)
        print(f"  {part}: {n_img} images, {n_obj} objects, {n_skip} photos skipped (no annotation or unreadable)")
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnc: {len(CLASSES)}\nnames: {CLASSES}\n")
    for part in ("train", "val"):
        json.dump(frcnn[part], open(f"frcnn_manifest_v2_{part}.json", "w"))
    print(f"wrote {a.out}/data.yaml and frcnn_manifest_v2_{{train,val}}.json")
    print("Next: python train_yolov5_v2.py")


if __name__ == "__main__":
    main()
