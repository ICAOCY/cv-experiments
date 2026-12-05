# -*- coding: utf-8 -*-
"""实验二 PartA：用 Oxford-IIIT Pet 的头部标注框构造小型 YOLO 数据集（100+ 张）"""
import os, sys, csv, shutil, random
import numpy as np
import xml.etree.ElementTree as ET
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(BASE), "data")
SRC_IMG = os.path.join(DATA, "pets", "images")
ANN = os.path.join(DATA, "annotations")
OUT = os.path.join(BASE, "yolo_dataset")
random.seed(2026)

N_TRAIN, N_VAL = 120, 40   # 作业要求：自定义小数据集 50~100 张（这里取 120/40，规模相近便于统计）


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """Windows 安全读图：cv2.imread 不支持中文路径，改用 fromfile + imdecode"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def load_meta():
    rows = []
    with open(os.path.join(DATA, "pets", "meta.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def bbox_of(image_id):
    p = os.path.join(ANN, "xmls", image_id + ".xml")
    if not os.path.exists(p):
        return None
    root = ET.parse(p).getroot()
    b = root.find("object").find("bndbox")
    return [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]


def main():
    rows = load_meta()
    random.shuffle(rows)
    picked = []
    for r in rows:
        bb = bbox_of(r["image_id"])
        if bb is None:
            continue
        picked.append((r["image_id"], bb))
    # 按 8:2 划分并限制数量，保持小数据集设定
    train, val = picked[:N_TRAIN], picked[N_TRAIN:N_TRAIN + N_VAL]
    for split, items in [("train", train), ("val", val)]:
        img_dir = os.path.join(OUT, "images", split)
        lbl_dir = os.path.join(OUT, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for iid, (x1, y1, x2, y2) in items:
            src = os.path.join(SRC_IMG, iid + ".jpg")
            shutil.copy(src, os.path.join(img_dir, iid + ".jpg"))
            h, w = imread_u(src).shape[:2]
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            with open(os.path.join(lbl_dir, iid + ".txt"), "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    yaml_path = os.path.join(OUT, "pet_head.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {OUT.replace(chr(92), '/')}\ntrain: images/train\nval: images/val\nnames:\n  0: pet_head\n")
    print("train", len(train), "val", len(val), "yaml", yaml_path)


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
