"""
train_yolov5_v2.py
==================
Trains the first-pass sign detector (YOLOv5 via the `ultralytics` package) on yolo_dataset_v2/, i.e. on the TRAIN
photos of the new split (clean + occluded). Validation uses the VAL photos; the test photos are never seen.

    pip install ultralytics
    python prepare_detector_dataset_v2.py --xml e
    python train_yolov5_v2.py
    python train_yolov5_v2.py --epochs 150 --batch 16

Weights end up in yolo_runs_v2/sign_detector_v2/weights/best.pt (used by full_pipeline.py --weights ...).
Faster R-CNN: train your existing torchvision script on frcnn_manifest_v2_train.json / _val.json
(labels are 1..4, 0 = background; same format as before).
"""
import os, argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="yolo_dataset_v2/data.yaml")
    ap.add_argument("--init", default="yolov5su.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default="yolo_runs_v2")
    ap.add_argument("--name", default="sign_detector_v2")
    a = ap.parse_args()
    if not os.path.exists(a.data):
        raise FileNotFoundError(f"{a.data} not found - run prepare_detector_dataset_v2.py first")
    from ultralytics import YOLO
    model = YOLO(a.init)
    model.train(data=os.path.abspath(a.data), imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, patience=a.patience,
                seed=a.seed, project=os.path.abspath(a.project), name=a.name, exist_ok=True)
    print(f"\nDone. Weights: {os.path.join(os.path.abspath(a.project), a.name, 'weights', 'best.pt')}")


if __name__ == "__main__":
    main()
