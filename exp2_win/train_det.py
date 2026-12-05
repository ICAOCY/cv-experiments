# -*- coding: utf-8 -*-
"""
实验二 PartA：在自建 Pet-head 小数据集上微调 YOLOv8n，计算 mAP@0.5 并可视化检测结果
对比实验：ImageNet 预训练权重微调 vs 从零训练
"""
import os, sys, json, shutil
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(BASE), "data")
FIG = os.path.join(BASE, "figs"); os.makedirs(FIG, exist_ok=True)
YAML = os.path.join(BASE, "yolo_dataset", "pet_head.yaml")


def imread_u(path):
    """Windows 安全读图（中文路径下 cv2.imread 会返回 None）"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def run(name, weights, epochs=40, imgsz=256, batch=8):
    model = YOLO("yolov8n.yaml" if weights.endswith(".yaml") else weights)
    model.train(data=YAML, epochs=epochs, imgsz=imgsz, batch=batch, workers=0, device="cpu",
                project=os.path.join(BASE, "runs"), name=name, exist_ok=True, seed=0,
                pretrained=bool(weights), optimizer="SGD", lr0=0.01, lrf=0.05,
                mosaic=0.5, fliplr=0.5, val=True, plots=False, verbose=False, cache=False)
    mt = model.val(data=YAML, imgsz=imgsz, batch=batch, device="cpu", verbose=False, plots=False)
    res = {"name": name, "weights": ("scratch" if weights.endswith(".yaml") else os.path.basename(weights)) if weights else "scratch",
           "epochs": epochs, "imgsz": imgsz,
           "mAP50": float(mt.box.map50), "mAP50_95": float(mt.box.map),
           "precision": float(mt.box.mp), "recall": float(mt.box.mr)}
    with open(os.path.join(BASE, f"det_{name}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("RESULT", json.dumps(res))
    return model, res


def visualize(model, name, n=6):
    val_dir = os.path.join(BASE, "yolo_dataset", "images", "val")
    files = sorted(os.listdir(val_dir))[:n]
    fig, axes = plt.subplots(2, 3, figsize=(6.2 * 3, 4.6 * 2))
    for ax, f in zip(axes.ravel(), files):
        p = os.path.join(val_dir, f)
        r = model.predict(p, imgsz=256, conf=0.25, device="cpu", verbose=False)[0]
        img = cv2.cvtColor(imread_u(p), cv2.COLOR_BGR2RGB)
        for b in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"pet_head {conf:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        ax.imshow(img); ax.axis("off"); ax.set_title(f, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig2_2_{name}_pred.png"), dpi=150)
    plt.close(fig)


def plot_curves(run_dir, name):
    import csv
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    def col(k):
        for kk in rows[0]:
            if kk.strip() == k:
                return np.array([float(r[kk]) for r in rows])
        return None
    ep = col("epoch")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, col("train/box_loss"), label="box loss")
    ax[0].plot(ep, col("train/cls_loss"), label="cls loss")
    ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_title(f"{name}: training losses")
    ax[1].plot(ep, col("metrics/mAP50(B)"), "o-", label="mAP@0.5")
    ax[1].plot(ep, col("metrics/mAP50-95(B)"), "s-", label="mAP@0.5:0.95")
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title(f"{name}: validation mAP")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig2_1_{name}_curves.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "pretrained"
    if which == "pretrained":
        m, r = run("yolov8n_pretrained", os.path.join(DATA, "yolov8n.pt"))
    else:
        m, r = run("yolov8n_scratch", "yolov8n.yaml")
    plot_curves(os.path.join(BASE, "runs", r["name"]), r["name"])
    visualize(m, r["name"])
