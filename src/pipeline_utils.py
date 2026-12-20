"""
pipeline_utils.py
=================
Pure numpy / OpenCV helpers for full_pipeline.py (no torch): VOC parsing, crop geometry identical to the
occlusion generator, paste-back of reconstructed pixels, NMS, detection matching and bootstrap statistics.
"""
import os
import xml.etree.ElementTree as ET
import numpy as np
import cv2

CLASSES = ["crosswalk", "speedlimit", "stop", "trafficlight"]      # same order as prepare_detector_dataset*.py


# ------------------------------------------------------------------ annotations
def parse_voc(xml_path, W=None, H=None):
    """-> list of (class_name, x1, y1, x2, y2) in photo pixels (clipped to the photo if W, H given)."""
    if not os.path.exists(xml_path):
        return []
    out = []
    for o in ET.parse(xml_path).getroot().findall("object"):
        b = o.find("bndbox")
        if b is None:
            continue
        name = (o.findtext("name") or "").strip().lower()
        x1, y1, x2, y2 = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if W is not None:
            x1, x2 = max(0.0, x1), min(float(W), x2)
        if H is not None:
            y1, y2 = max(0.0, y1), min(float(H), y2)
        if x2 > x1 and y2 > y1:
            out.append((name, x1, y1, x2, y2))
    return out


# ------------------------------------------------------------------ crop geometry (same rule as occlusion_generator.crop_square)
def crop_window(box, margin=0.0):
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    s = max(2, int(round(side)))
    x0, y0 = int(round((x1 + x2) / 2 - side / 2)), int(round((y1 + y2) / 2 - side / 2))
    return x0, y0, s


def crop_square(img, box, S=256, margin=0.0, interp=cv2.INTER_AREA):
    """Square window around `box` (side = longer box side), reflect-padded outside the photo, resized to SxS.
    Returns (crop, window) with window = (x0, y0, s) in photo coordinates."""
    x0, y0, s = crop_window(box, margin)
    pad = s
    arrp = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    patch = arrp[y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s]
    return cv2.resize(patch, (S, S), interpolation=interp), (x0, y0, s)


def paste_back(photo, recon, mask, window, mode="mask", dil_px=4, box=None, feather=1.5):
    """Blend the reconstructed 256x256 crop back into `photo` (uint8 RGB, modified in place and returned).
    mode 'mask'  : only where the (dilated, feathered) predicted occlusion mask is set; visible pixels stay original
         'box'   : everywhere inside the detected box
         'window': the whole square window"""
    x0, y0, s = window
    H, W = photo.shape[:2]
    rec = cv2.resize(recon, (s, s), interpolation=cv2.INTER_CUBIC)
    if mode == "window":
        a = np.ones((s, s), np.float32)
    elif mode == "box":
        a = np.zeros((s, s), np.float32)
        bx1, by1, bx2, by2 = box
        ya, yb = int(np.clip(round(by1 - y0), 0, s)), int(np.clip(round(by2 - y0), 0, s))
        xa, xb = int(np.clip(round(bx1 - x0), 0, s)), int(np.clip(round(bx2 - x0), 0, s))
        a[ya:yb, xa:xb] = 1.0
    else:
        m = (mask > 0).astype(np.uint8)
        if dil_px > 0:
            m = cv2.dilate(m, np.ones((2 * dil_px + 1, 2 * dil_px + 1), np.uint8))
        a = cv2.resize(m.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
        if feather > 0:
            a = cv2.GaussianBlur(a, (0, 0), feather)
    a = np.clip(a, 0, 1)
    xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if xs1 <= xs0 or ys1 <= ys0:
        return photo
    al = a[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0, None]
    rc = rec[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0].astype(np.float32)
    reg = photo[ys0:ys1, xs0:xs1].astype(np.float32)
    photo[ys0:ys1, xs0:xs1] = np.clip(al * rc + (1 - al) * reg, 0, 255).astype(np.uint8)
    return photo


# ------------------------------------------------------------------ boxes, NMS, matching
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores); keep = []
    while len(order):
        i = order[0]; keep.append(i)
        if len(order) == 1:
            break
        iou = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][iou < thr]
    return np.array(keep, dtype=int)


def empty_dets():
    return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)


def select(dets, mask):
    b, s, c = dets
    return b[mask], s[mask], c[mask]


def merge_dets(d1, d2, thr=0.5):
    """Union of two detection sets followed by class-wise NMS (first-pass detections are never discarded unless
    a higher-scoring box of the same class overlaps them)."""
    b = np.concatenate([d1[0], d2[0]]); s = np.concatenate([d1[1], d2[1]]); c = np.concatenate([d1[2], d2[2]])
    if len(b) == 0:
        return empty_dets()
    keep = []
    for k in np.unique(c):
        idx = np.where(c == k)[0]
        keep += idx[nms(b[idx], s[idx], thr)].tolist()
    keep = np.array(sorted(keep, key=lambda i: -s[i]), dtype=int)
    return b[keep], s[keep], c[keep]


def match(gt_boxes, gt_cls, dets, iou_thr=0.5):
    """Greedy matching by score. A detection is a TP if it overlaps an unmatched ground-truth box of the SAME class
    with IoU >= iou_thr. `loc_tp` ignores the class (localisation only). Returns counts."""
    db, ds, dc = dets
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4); gt_cls = np.asarray(gt_cls, int)
    ngt, ndt = len(gt_boxes), len(db)
    res = {"n_gt": ngt, "n_det": ndt}
    iou = iou_matrix(db, gt_boxes) if ngt and ndt else np.zeros((ndt, ngt))
    for tag, need_cls in (("tp", True), ("loc_tp", False)):
        used = np.zeros(ngt, bool); tp = 0
        for i in np.argsort(-ds):
            best, bv = -1, iou_thr
            for j in range(ngt):
                if used[j] or (need_cls and gt_cls[j] != dc[i]):
                    continue
                if iou[i, j] >= bv:
                    best, bv = j, iou[i, j]
            if best >= 0:
                used[best] = True; tp += 1
        res[tag] = tp
    res["fp"] = ndt - res["tp"]; res["fn"] = ngt - res["tp"]
    return res


# ------------------------------------------------------------------ statistics
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else float("nan")
    return p, r, f


def boot_prf(groups, tp, fp, fn, loc_tp, rng, R=2000, other=None):
    """Bootstrap over photos. groups: photo index per record; tp/fp/fn/loc_tp: per-record counts.
    Returns mean and 95% CI for precision, recall, F1 and localisation recall. If `other` (tuple of the same four
    arrays for a second condition) is given, also the paired difference (this - other)."""
    groups = np.asarray(groups); P = groups.max() + 1
    def agg(a):
        return np.bincount(groups, weights=np.asarray(a, float), minlength=P)
    A = [agg(x) for x in (tp, fp, fn, loc_tp)]
    B = [agg(x) for x in other] if other is not None else None
    ids = rng.integers(0, P, size=(R, P))
    def stats(arrs, ids_=None):
        if ids_ is None:
            t, f, n, l = [a.sum() for a in arrs]
            p, r, f1 = prf(t, f, n); return np.array([p, r, f1, l / max(1, t + n)])
        t, f, n, l = [a[ids_].sum(1) for a in arrs]
        with np.errstate(invalid="ignore", divide="ignore"):
            p = t / (t + f); r = t / (t + n); f1 = 2 * p * r / (p + r); lr = l / (t + n)
        return np.stack([p, r, f1, lr], 1)
    point = stats(A); boot = stats(A, ids)
    names = ["precision", "recall", "f1", "loc_recall"]
    out = {k: {"mean": float(point[i]), "lo": float(np.nanpercentile(boot[:, i], 2.5)),
               "hi": float(np.nanpercentile(boot[:, i], 97.5))} for i, k in enumerate(names)}
    if B is not None:
        pb, bb = stats(B), stats(B, ids)
        out["diff"] = {k: {"mean": float(point[i] - pb[i]), "lo": float(np.nanpercentile(boot[:, i] - bb[:, i], 2.5)),
                           "hi": float(np.nanpercentile(boot[:, i] - bb[:, i], 97.5))} for i, k in enumerate(names)}
    return out
