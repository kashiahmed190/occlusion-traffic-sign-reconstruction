"""
full_pipeline.py
================
Occlusion-aware sign detection pipeline, end to end, with NO ground-truth masks or boxes at inference.

  photo --> [1] sign detector (YOLOv5 / Faster R-CNN, low confidence = proposals)
        --> [2] OccDet-Net on the square crop of every proposal  -> occlusion mask + occlusion level
        --> [3] trigger: decide which proposals to reconstruct (label-free)
        --> [4] Model E reconstructs the triggered crops (input: crop, predicted mask, its 15x15 dilation)
        --> [5] reconstructed pixels are blended back into the photo (only where the mask is set) and the
                detector is run again; final = first-pass detections UNION second-pass detections (class-wise NMS)

Trigger modes
  never       first pass only (baseline: occluded photo, no reconstruction)
  always      reconstruct every proposal
  level       reconstruct if predicted occlusion level >= tau_level
  level_conf  reconstruct if predicted level >= tau_level AND first-pass confidence < tau_trust
              (confident detections are trusted and left alone)

Commands (run in this order)
  python prepare_detector_dataset_v2.py --xml e          # detector data from the NEW split (train+val photos only)
  python train_yolov5_v2.py                              # first-pass detector, never sees test photos
  python full_pipeline.py evaluate --split val  --weights yolo_runs_v2/sign_detector_v2/weights/best.pt \\
         --tau-level 0.05 0.10 0.20 0.30                 # choose tau on VAL
  python full_pipeline.py evaluate --split test --weights ... --tau-level 0.10 --tau-trust 0.6   # once, final
  python full_pipeline.py latency  --weights ...         # end-to-end time per photo, stage by stage
  python full_pipeline.py demo --photo occ_dataset/photos/occluded/50/road113.png --weights ...

Evaluation protocol: detection at IoU 0.5, a detection is correct only if its class matches; precision, recall,
F1 with 95% bootstrap CIs over photos; conditions: clean photos (upper bound), occluded without reconstruction,
and each trigger. Thresholds (conf_accept, tau) are chosen on VAL, never on test.
"""
import os, sys, json, csv, time, argparse, random
import numpy as np
import cv2
import torch
import torch.nn.functional as F

import pipeline_utils as U
import occlusion_detector as OD          # OccDet-Net
import evaluate_test_v2 as EV            # loads Model E exactly as in the reconstruction evaluation
T = EV.T
DEVICE = T.DEVICE
CLASSES = U.CLASSES


# ===================================================================== first-pass detector
class SignDetector:
    """detect(img_rgb_uint8) -> (boxes[N,4] xyxy float32, scores[N], class_ids[N] 0-indexed, sorted by score)."""
    def __init__(self, kind, weights, conf, iou=0.45, imgsz=640, repo=None, num_classes=len(CLASSES) + 1):
        self.kind, self.imgsz = kind, imgsz
        if kind == "yolo":
            if repo and os.path.isdir(repo):                                   # local github.com/ultralytics/yolov5 clone
                self.model = torch.hub.load(repo, "custom", path=weights, source="local")
                self.model.conf, self.model.iou = conf, iou
                self.model.to(DEVICE).eval(); self.backend = "hub"
            else:                                                              # `pip install ultralytics`
                from ultralytics import YOLO
                self.model = YOLO(weights); self.conf, self.iou = conf, iou; self.backend = "ultralytics"
        elif kind == "frcnn":
            from torchvision.models.detection import fasterrcnn_resnet50_fpn
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            m = fasterrcnn_resnet50_fpn(weights=None)
            m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
            state = torch.load(weights, map_location=DEVICE)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            m.load_state_dict(state); m.roi_heads.score_thresh = conf; m.roi_heads.nms_thresh = iou
            self.model = m.to(DEVICE).eval(); self.backend = "frcnn"
        else:
            raise ValueError(kind)

    @torch.no_grad()
    def detect(self, img_rgb):
        if self.backend == "hub":                                              # AutoShape expects RGB
            p = self.model(img_rgb, size=self.imgsz).xyxy[0].cpu().numpy()
            b, s, c = p[:, :4], p[:, 4], p[:, 5].astype(int)
        elif self.backend == "ultralytics":                                    # numpy input is treated as BGR
            r = self.model.predict(np.ascontiguousarray(img_rgb[:, :, ::-1]), conf=self.conf, iou=self.iou,
                                   imgsz=self.imgsz, verbose=False)[0].boxes
            b, s, c = r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)
        else:
            t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(DEVICE)
            o = self.model([t])[0]
            b, s, c = o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy().astype(int) - 1
        o = np.argsort(-s)
        return b[o].astype(np.float32), s[o].astype(np.float32), c[o]


# ===================================================================== timing
class Timer:
    def __init__(self):
        self.t = {}

    def block(self, name):
        tm = self
        class _B:
            def __enter__(s):
                if DEVICE.type == "cuda": torch.cuda.synchronize()
                s.t0 = time.perf_counter()
            def __exit__(s, *a):
                if DEVICE.type == "cuda": torch.cuda.synchronize()
                tm.t[name] = tm.t.get(name, 0.0) + (time.perf_counter() - s.t0) * 1000
        return _B()


# ===================================================================== the pipeline
class Pipeline:
    def __init__(self, det, occ, occ_thr, recon, a):
        self.det, self.occ, self.thr, self.recon, self.a = det, occ, occ_thr, recon, a

    @torch.no_grad()
    def occlusion_stage(self, photo, boxes):
        """Square crops around the proposals -> OccDet-Net. Returns per-proposal dict list (cov = NaN if too small)."""
        S = OD.SIZE[0]
        info = [{"ok": False, "cov": float("nan"), "mask": None, "crop": None, "win": None} for _ in boxes]
        idx, crops = [], []
        for i, b in enumerate(boxes):
            crop, win = U.crop_square(photo, b, S, 0.0)
            info[i]["win"], info[i]["crop"] = win, crop
            if max(b[2] - b[0], b[3] - b[1]) >= self.a.min_side:
                info[i]["ok"] = True; idx.append(i); crops.append(crop)
        if crops:
            x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
            logit, cov = self.occ(x)
            masks = (torch.sigmoid(logit) > self.thr).float()
            for k, i in enumerate(idx):
                info[i]["cov"] = float(cov[k]); info[i]["mask"] = masks[k:k + 1]; info[i]["x"] = x[k:k + 1]
        return info

    @torch.no_grad()
    def reconstruct(self, info, which):
        """Model E on [crop, predicted mask, 15x15 dilation of it] for the proposals in `which`."""
        if not which:
            return {}
        x = torch.cat([info[i]["x"] for i in which]); m = torch.cat([info[i]["mask"] for i in which])
        y = self.recon(torch.cat([x, m, F.max_pool2d(m, 15, 1, 7)], 1)).clamp(0, 1)
        y = (y.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return {i: y[k] for k, i in enumerate(which)}

    def triggered(self, cfg, info, scores):
        mode, tau, trust = cfg
        out = []
        for i, d in enumerate(info):
            if not d["ok"] or mode == "never":
                continue
            if mode == "always" or (mode in ("level", "level_conf") and d["cov"] >= tau):
                if mode == "level_conf" and scores[i] >= trust:
                    continue
                out.append(i)
        return out

    def run(self, photo, cfgs, return_extra=False):
        """photo: HxWx3 uint8 RGB. cfgs: {name: (mode, tau_level, tau_trust)}. -> {name: result dict}"""
        a = self.a
        boxes, scores, cls = self.det.detect(photo)
        boxes, scores, cls = boxes[:a.max_props], scores[:a.max_props], cls[:a.max_props]
        acc = scores >= a.conf_accept
        first = U.select((boxes, scores, cls), acc)
        info = self.occlusion_stage(photo, boxes) if len(boxes) else []
        trig = {n: self.triggered(c, info, scores) for n, c in cfgs.items()}
        union = sorted(set(i for v in trig.values() for i in v))
        rec = self.reconstruct(info, union)
        res = {}
        for n, S in trig.items():
            if not S:
                final = first
            else:
                p2 = photo.copy()
                for i in S:
                    U.paste_back(p2, rec[i], (info[i]["mask"][0, 0].cpu().numpy() > 0.5).astype(np.uint8), info[i]["win"],
                                 mode=a.paste, dil_px=a.dil_px, box=boxes[i])
                b2, s2, c2 = self.det.detect(p2)
                final = U.merge_dets(first, U.select((b2, s2, c2), s2 >= a.conf_accept), a.nms_iou)
            res[n] = {"dets": final, "n_trig": len(S), "n_prop": int(len(boxes)), "triggered": S}
        if return_extra:
            res["_extra"] = {"boxes": boxes, "scores": scores, "cls": cls, "info": info, "first": first}
        return res

    def run_timed(self, photo, cfg):
        """Single configuration, with a stage-by-stage clock (deployment path: only triggered crops are reconstructed)."""
        tm, a = Timer(), self.a
        with tm.block("1_detect_first_pass"):
            boxes, scores, cls = self.det.detect(photo)
        boxes, scores, cls = boxes[:a.max_props], scores[:a.max_props], cls[:a.max_props]
        first = U.select((boxes, scores, cls), scores >= a.conf_accept)
        with tm.block("2_occlusion_detection"):
            info = self.occlusion_stage(photo, boxes) if len(boxes) else []
        S = self.triggered(cfg, info, scores)
        with tm.block("3_reconstruction"):
            rec = self.reconstruct(info, S)
        final = first
        if S:
            with tm.block("4_paste_back"):
                p2 = photo.copy()
                for i in S:
                    U.paste_back(p2, rec[i], (info[i]["mask"][0, 0].cpu().numpy() > 0.5).astype(np.uint8), info[i]["win"],
                                 mode=a.paste, dil_px=a.dil_px, box=boxes[i])
            with tm.block("5_detect_second_pass"):
                b2, s2, c2 = self.det.detect(p2)
            final = U.merge_dets(first, U.select((b2, s2, c2), s2 >= a.conf_accept), a.nms_iou)
        tm.t["total"] = sum(tm.t.values())
        return final, tm.t, len(S), len(boxes)


# ===================================================================== setup helpers
def build(a):
    det = SignDetector(a.detector, a.weights, a.conf_prop, a.det_iou, a.imgsz, a.yolo_repo)
    occ, thr, _ = OD.load_detector(a.occ_ckpt)
    cfgE = next(c for c in T.MODELS if c["name"].split("_")[1] == a.recon_letter)
    recon, ep = EV.load_model(cfgE, os.path.join(cfgE["save_dir"] + a.suffix, cfgE["ckpt"]))
    print(f"detector: {a.detector} ({a.weights}) | OccDet-Net threshold {thr} | reconstruction: {cfgE['name']} (epoch {ep})")
    return Pipeline(det, occ, thr, recon, a)


def make_cfgs(a):
    cfgs = {}
    for m in a.triggers:
        if m in ("never", "always"):
            cfgs[m] = (m, 0.0, 1.0)
        else:
            for t in a.tau_level:
                cfgs[f"{m}@{t:g}" + (f"/{a.tau_trust:g}" if m == "level_conf" else "")] = (m, t, a.tau_trust)
    if "never" not in cfgs:
        cfgs = {"never": ("never", 0.0, 1.0), **cfgs}
    return cfgs


def imread_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_items(a):
    split = json.load(open(a.manifest or os.path.join(a.data_root, "manifest_photos.json")))[a.split]
    by = {}
    for r in split:
        by.setdefault(r["stem"], {})[int(r["level"])] = r
    stems = sorted(by)
    if a.limit:
        stems = stems[::max(1, len(stems) // a.limit)][:a.limit]
    return stems, by


def gt_for(a, stem, shape):
    H, W = shape[:2]
    g = [o for o in U.parse_voc(os.path.join(a.xml, stem + ".xml"), W, H) if o[0] in CLASSES]
    return np.array([o[1:] for o in g], float).reshape(-1, 4), np.array([CLASSES.index(o[0]) for o in g], int)


# ===================================================================== evaluate
@torch.no_grad()
def cmd_evaluate(a):
    pipe = build(a); cfgs = make_cfgs(a)
    stems, by = load_items(a)
    print(f"split {a.split}: {len(stems)} photos | configurations: {list(cfgs)} | conf_accept {a.conf_accept}")
    recs = []                                                   # one record per (condition, photo, level)
    t0 = time.time()
    for n, stem in enumerate(stems):
        any_r = next(iter(by[stem].values()))
        clean = imread_rgb(os.path.join(a.data_root, any_r["clean_path"]))
        gtb, gtc = gt_for(a, stem, clean.shape)
        b, s, c = pipe.det.detect(clean); keep = s >= a.conf_accept
        r = U.match(gtb, gtc, (b[keep], s[keep], c[keep]), a.iou_eval)
        recs.append(dict(cond="clean", stem=stem, level=0, n_trig=0, n_prop=int(keep.sum()), **r))
        for L in sorted(by[stem]):
            photo = imread_rgb(os.path.join(a.data_root, by[stem][L]["occ_path"]))
            res = pipe.run(photo, cfgs)
            for name, o in res.items():
                r = U.match(gtb, gtc, o["dets"], a.iou_eval)
                recs.append(dict(cond=name, stem=stem, level=L, n_trig=o["n_trig"], n_prop=o["n_prop"], **r))
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(stems)} photos  ({time.time() - t0:.0f}s)")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"per_record_{a.split}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    names = ["clean"] + list(cfgs)
    sid = {s: i for i, s in enumerate(stems)}; rng = np.random.default_rng(0)
    def arrays(cond, level=None):
        rr = [r for r in recs if r["cond"] == cond and ((r["level"] == 0) if cond == "clean" else (r["level"] > 0 if level is None else r["level"] == level))]
        return (np.array([sid[r["stem"]] for r in rr]), *[np.array([r[k] for r in rr]) for k in ("tp", "fp", "fn", "loc_tp")],
                sum(r["n_trig"] for r in rr), sum(r["n_prop"] for r in rr))
    out = {"split": a.split, "n_photos": len(stems), "conf_accept": a.conf_accept, "iou": a.iou_eval, "overall": {}, "per_level": {}, "paired_vs_never": {}}
    base = arrays("never")
    for nme in names:
        g, tp, fp, fn, lt, ntr, npr = arrays(nme)
        o = out["overall"][nme] = U.boot_prf(g, tp, fp, fn, lt, rng)
        o["trigger_rate"] = ntr / max(1, npr); o["counts"] = {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())}
        if nme not in ("clean", "never"):
            out["paired_vs_never"][nme] = U.boot_prf(g, tp, fp, fn, lt, rng, other=base[1:5])["diff"]
        for L in sorted({r["level"] for r in recs if r["level"] > 0}) if nme != "clean" else []:
            g2, tp2, fp2, fn2, lt2, _, _ = arrays(nme, L)
            out["per_level"].setdefault(nme, {})[str(L)] = dict(zip(("precision", "recall", "f1"), U.prf(tp2.sum(), fp2.sum(), fn2.sum())))
    json.dump(out, open(os.path.join(a.out, f"summary_{a.split}.json"), "w"), indent=2)

    f_ = lambda d: f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
    print(f"\nDETECTION on {a.split} photos (IoU {a.iou_eval}, class must match, confidence >= {a.conf_accept}); levels 10-80 pooled")
    hdr = f"{'condition':<22}{'precision':>22}{'recall':>22}{'F1':>22}{'trigger rate':>14}"
    print(hdr); print("-" * len(hdr))
    for nme in names:
        o = out["overall"][nme]
        print(f"{nme:<22}{f_(o['precision']):>22}{f_(o['recall']):>22}{f_(o['f1']):>22}{o['trigger_rate']:>14.2f}")
    print("\nPAIRED DIFFERENCE vs 'never' (reconstruction minus no reconstruction; CI excluding 0 = reliable)")
    for nme, d in out["paired_vs_never"].items():
        print(f"  {nme:<22} recall {d['recall']['mean']:+.3f} [{d['recall']['lo']:+.3f},{d['recall']['hi']:+.3f}]   "
              f"precision {d['precision']['mean']:+.3f} [{d['precision']['lo']:+.3f},{d['precision']['hi']:+.3f}]   "
              f"F1 {d['f1']['mean']:+.3f} [{d['f1']['lo']:+.3f},{d['f1']['hi']:+.3f}]")
    lv = sorted({int(L) for v in out["per_level"].values() for L in v})
    print("\nRECALL per occlusion level")
    print(f"{'condition':<22}" + "".join(f"{L:>8}%" for L in lv))
    for nme in names[1:]:
        print(f"{nme:<22}" + "".join(f"{out['per_level'][nme][str(L)]['recall']:>9.3f}" for L in lv))
    print(f"\nsaved to {a.out}/ (summary_{a.split}.json, per_record_{a.split}.csv)")


# ===================================================================== latency
def _bench(fn, n=100, warm=20):
    for _ in range(warm): fn()
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn()
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts)), float(np.median(ts)), float(np.percentile(ts, 95))


@torch.no_grad()
def cmd_latency(a):
    pipe = build(a); cfg = list(make_cfgs(a).values())[-1]
    S = OD.SIZE[0]
    # 1) micro-benchmark: fixed crop batches, GPU already warm (model speed, no data effects)
    micro = {}
    for b in (1, 4, 16):
        x = torch.rand(b, 3, S, S, device=DEVICE); m = (torch.rand(b, 1, S, S, device=DEVICE) > 0.7).float()
        xin = torch.cat([x, m, F.max_pool2d(m, 15, 1, 7)], 1)
        micro[f"batch{b}"] = {"occdet_net_ms": _bench(lambda: pipe.occ(x), 100, 20),
                              "model_E_ms": _bench(lambda: pipe.recon(xin), 100, 20)}
    # 2) warm every batch size the pipeline can produce, then time real photos
    for b in range(1, a.max_props + 1):
        x = torch.rand(b, 3, S, S, device=DEVICE); m = (torch.rand(b, 1, S, S, device=DEVICE) > 0.7).float()
        pipe.occ(x); pipe.recon(torch.cat([x, m, F.max_pool2d(m, 15, 1, 7)], 1))
    stems, by = load_items(a)
    files = [os.path.join(a.data_root, r["occ_path"]) for s_ in stems for r in by[s_].values()]
    random.Random(0).shuffle(files); files = files[:a.n + a.warmup]
    rows = []
    for k, f in enumerate(files):
        _, t, nt, npr = pipe.run_timed(imread_rgb(f), cfg)
        if k >= a.warmup: rows.append((t, nt, npr))
    keys = sorted({k for t, _, _ in rows for k in t})
    out = {"config": list(cfg), "n_photos": len(rows), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "mean_proposals": float(np.mean([r[2] for r in rows])), "mean_triggered": float(np.mean([r[1] for r in rows])),
           "photos_with_proposals": int(sum(r[2] > 0 for r in rows)), "photos_reconstructed": int(sum(r[1] > 0 for r in rows)),
           "micro_ms(mean,median,p95)": micro, "stages_ms": {}}
    for k in keys:
        ran = np.array([t[k] for t, _, _ in rows if k in t]); allv = np.array([t.get(k, 0.0) for t, _, _ in rows])
        out["stages_ms"][k] = {"n_photos_ran": int(len(ran)), "mean_when_ran": float(ran.mean()) if len(ran) else None,
                               "median_when_ran": float(np.median(ran)) if len(ran) else None,
                               "p95_when_ran": float(np.percentile(ran, 95)) if len(ran) else None, "mean_all_photos": float(allv.mean())}
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(os.path.join(a.out, "latency.json"), "w"), indent=2)
    print(f"\nLATENCY ({out['device']}, {len(rows)} occluded photos, config {cfg})")
    print(f"photos with >=1 proposal: {out['photos_with_proposals']}, with >=1 reconstructed crop: {out['photos_reconstructed']}")
    print("\nMODEL SPEED, fixed batches (warm GPU, mean / median / p95 ms)")
    for b, v in micro.items():
        print(f"  {b:<8} OccDet-Net {v['occdet_net_ms'][0]:6.2f} / {v['occdet_net_ms'][1]:6.2f} / {v['occdet_net_ms'][2]:6.2f}   "
              f"Model E {v['model_E_ms'][0]:6.2f} / {v['model_E_ms'][1]:6.2f} / {v['model_E_ms'][2]:6.2f}")
    print("\nREAL PHOTOS, stage time over the photos where the stage ran (mean / median / p95 ms), and mean over ALL photos")
    for k in keys:
        s_ = out["stages_ms"][k]
        if s_["n_photos_ran"]:
            print(f"  {k:<24} n={s_['n_photos_ran']:<4} {s_['mean_when_ran']:7.2f} / {s_['median_when_ran']:7.2f} / {s_['p95_when_ran']:7.2f}   all-photo mean {s_['mean_all_photos']:7.2f}")
    print(f"  proposals per photo {out['mean_proposals']:.2f}, triggered {out['mean_triggered']:.2f}")


# ===================================================================== demo
@torch.no_grad()
def cmd_demo(a):
    pipe = build(a); cfgs = make_cfgs(a); name = list(cfgs)[-1]
    photo = imread_rgb(a.photo)
    res = pipe.run(photo, cfgs, return_extra=True)
    ex = res.pop("_extra")
    def draw(img, dets, color, thick=2):
        o = np.ascontiguousarray(img[:, :, ::-1]).copy()
        for (x1, y1, x2, y2), s, c in zip(*dets):
            cv2.rectangle(o, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
            cv2.putText(o, f"{CLASSES[c]} {s:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return o
    left = draw(photo, ex["first"], (0, 0, 255))
    for i in res[name]["triggered"]:
        x1, y1, x2, y2 = ex["boxes"][i]
        cv2.putText(left, f"occ {ex['info'][i]['cov'] * 100:.0f}%", (int(x1), int(y2) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    right = draw(photo, res[name]["dets"], (0, 160, 0))
    cv2.imwrite(a.out_image, np.hstack([left, right]))
    print(f"{name}: {res[name]['n_trig']} of {res[name]['n_prop']} proposals reconstructed -> {a.out_image}")
    for i, d in enumerate(ex["info"]):
        print(f"  proposal {i}: {CLASSES[ex['cls'][i]]} conf {ex['scores'][i]:.2f} predicted occlusion {d['cov'] * 100:.0f}%")


# ===================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--data-root", default="occ_dataset"); p.add_argument("--manifest", default=None)
        p.add_argument("--xml", default="e"); p.add_argument("--split", default="test", choices=["val", "test"])
        p.add_argument("--detector", default="yolo", choices=["yolo", "frcnn"])
        p.add_argument("--weights", default="yolo_runs_v2/sign_detector_v2/weights/best.pt")
        p.add_argument("--yolo-repo", default=None, help="local yolov5 clone (torch.hub); default: ultralytics package")
        p.add_argument("--imgsz", type=int, default=640); p.add_argument("--det-iou", type=float, default=0.45)
        p.add_argument("--conf-prop", type=float, default=0.05, help="detector confidence floor: proposals")
        p.add_argument("--conf-accept", type=float, default=0.25, help="confidence needed for a final detection")
        p.add_argument("--nms-iou", type=float, default=0.5); p.add_argument("--iou-eval", type=float, default=0.5)
        p.add_argument("--max-props", type=int, default=16); p.add_argument("--min-side", type=int, default=32)
        p.add_argument("--occ-ckpt", default="occ_detector_v2/best_occdet.pth")
        p.add_argument("--recon-letter", default="E"); p.add_argument("--suffix", default="_v2")
        p.add_argument("--triggers", nargs="+", default=["never", "always", "level", "level_conf"],
                       choices=["never", "always", "level", "level_conf"])
        p.add_argument("--tau-level", type=float, nargs="+", default=[0.10])
        p.add_argument("--tau-trust", type=float, default=0.60)
        p.add_argument("--paste", default="mask", choices=["mask", "box", "window"]); p.add_argument("--dil-px", type=int, default=4)
        p.add_argument("--limit", type=int, default=0, help="use at most N photos (smoke test)")
    e = sub.add_parser("evaluate"); common(e); e.add_argument("--out", default="eval_pipeline_full_v2")
    l = sub.add_parser("latency"); common(l); l.add_argument("--out", default="eval_pipeline_full_v2")
    l.add_argument("--n", type=int, default=100); l.add_argument("--warmup", type=int, default=10)
    d = sub.add_parser("demo"); common(d); d.add_argument("--photo", required=True); d.add_argument("--out-image", default="demo_pipeline.png")
    a = ap.parse_args()
    {"evaluate": cmd_evaluate, "latency": cmd_latency, "demo": cmd_demo}[a.cmd](a)


if __name__ == "__main__":
    main()
