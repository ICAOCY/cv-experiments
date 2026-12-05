# -*- coding: utf-8 -*-
"""
实验二 PartB：Oxford-IIIT Pet 三分割（pet / background / boundary）
- 从零实现 U-Net（可切换是否使用跳跃连接，用于对比实验）
- 指标：像素准确率 Pixel Acc、mIoU（含各类 IoU）
- 输出：训练曲线、原图/真实掩码/预测掩码对比图、指标 json
用法：
  python3 unet_seg.py --skip 1     # 完整 U-Net
  python3 unet_seg.py --skip 0     # 无跳跃连接的编码-解码网络（对比）
"""
import os, sys, csv, json, time, argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(BASE), "data")
IMG_DIR = os.path.join(DATA, "pets", "images")
TRIM_DIR = os.path.join(DATA, "annotations", "trimaps")
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """Windows 安全读图：cv2.imread 不支持中文路径"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def list_ids(split, n):
    rows = []
    with open(os.path.join(DATA, "pets", "meta.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and os.path.exists(os.path.join(TRIM_DIR, r["image_id"] + ".png")):
                rows.append(r["image_id"])
    rows.sort()
    return rows[:n]


class PetSeg(Dataset):
    def __init__(self, ids, size=96, train=True):
        self.ids, self.size, self.train = ids, size, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = imread_u(os.path.join(IMG_DIR, iid + ".jpg"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        msk = imread_u(os.path.join(TRIM_DIR, iid + ".png"), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        # 以目标框为中心做正方形裁剪，避免长宽比失真
        s = max(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        img = cv2.copyMakeBorder(img, max(0, -y0), max(0, -y0), max(0, -x0), max(0, -x0),
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
        msk = cv2.copyMakeBorder(msk, max(0, -y0), max(0, -y0), max(0, -x0), max(0, -x0),
                                 cv2.BORDER_CONSTANT, value=2)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(msk, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train and np.random.rand() < 0.5:      # 水平翻转增强
            img, msk = img[:, ::-1], msk[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        y = torch.from_numpy(np.ascontiguousarray(msk)).long() - 1   # 1,2,3 -> 0,1,2
        return x, y


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """base=16 的轻量 U-Net；use_skip=False 时退化为普通编码-解码网络"""

    def __init__(self, base=16, n_cls=3, use_skip=True):
        super().__init__()
        b = base
        self.use_skip = use_skip
        self.e1 = DoubleConv(3, b)
        self.e2 = DoubleConv(b, b * 2)
        self.e3 = DoubleConv(b * 2, b * 4)
        self.e4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.d3 = DoubleConv(b * 8 if use_skip else b * 4, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.d2 = DoubleConv(b * 4 if use_skip else b * 2, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.d1 = DoubleConv(b * 2 if use_skip else b, b)
        self.head = nn.Conv2d(b, n_cls, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.u3(e4)
        d3 = self.d3(torch.cat([d3, e3], 1) if self.use_skip else d3)
        d2 = self.u2(d3)
        d2 = self.d2(torch.cat([d2, e2], 1) if self.use_skip else d2)
        d1 = self.u1(d2)
        d1 = self.d1(torch.cat([d1, e1], 1) if self.use_skip else d1)
        return self.head(d1)


def evaluate(model, loader, n_cls=3):
    model.eval()
    inter = np.zeros(n_cls); union = np.zeros(n_cls); correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item(); total += y.numel()
            for c in range(n_cls):
                pc, tc = (pred == c), (y == c)
                inter[c] += (pc & tc).sum().item(); union[c] += (pc | tc).sum().item()
    iou = inter / np.maximum(union, 1)
    return correct / total, float(np.mean(iou)), iou.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--train_n", type=int, default=1200)
    ap.add_argument("--val_n", type=int, default=300)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    tag = "unet" if args.skip else "noskip"

    tr_ids, va_ids = list_ids("train", args.train_n), list_ids("test", args.val_n)
    tr = DataLoader(PetSeg(tr_ids, args.size, True), batch_size=args.bs, shuffle=True, num_workers=0)
    va = DataLoader(PetSeg(va_ids, args.size, False), batch_size=args.bs, shuffle=False, num_workers=0)
    print(f"[{tag}] train {len(tr_ids)} val {len(va_ids)} size {args.size}")

    model = UNet(16, 3, use_skip=bool(args.skip))
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    # 边界类像素很少，给一点类别权重
    weight = torch.tensor([1.0, 0.5, 3.0])
    crit = nn.CrossEntropyLoss(weight=weight)

    hist = {"loss": [], "val_acc": [], "val_miou": []}
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tot = 0; n = 0
        for x, y in tr:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        acc, miou, ious = evaluate(model, va)
        hist["loss"].append(tot / n); hist["val_acc"].append(acc); hist["val_miou"].append(miou)
        print(f"ep{ep+1} loss {tot/n:.4f} val_acc {acc:.4f} mIoU {miou:.4f} ({time.time()-t0:.0f}s)")

    acc, miou, ious = evaluate(model, va)
    torch.save(model.state_dict(), os.path.join(BASE, f"seg_{tag}.pt"))

    # ---- 训练曲线
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(hist["loss"], "o-"); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["val_acc"], "s-", label="pixel acc")
    ax[1].plot(hist["val_miou"], "^-", label="mIoU")
    ax[1].set_title("validation"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig2_4_{tag}_curves.png"), dpi=160); plt.close(fig)

    # ---- 可视化：原图 / GT / 预测
    ds = PetSeg(va_ids[:6], args.size, False)
    palette = np.array([[0, 200, 0], [40, 40, 40], [255, 210, 0]], dtype=np.uint8)
    fig, axes = plt.subplots(3, 6, figsize=(15, 8))
    for i in range(6):
        x, y = ds[i]
        with torch.no_grad():
            p = model(x.unsqueeze(0)).argmax(1)[0].numpy()
        img = (x.numpy().transpose(1, 2, 0) * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]).clip(0, 1)
        axes[0, i].imshow(img); axes[1, i].imshow(palette[y.numpy()]); axes[2, i].imshow(palette[p])
        for r in range(3):
            axes[r, i].axis("off")
    axes[0, 0].set_title("image", fontsize=9); axes[1, 0].set_title("ground truth", fontsize=9)
    axes[2, 0].set_title("prediction", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig2_5_{tag}_vis.png"), dpi=160); plt.close(fig)

    out = {"model": tag, "params": n_par, "pixel_acc": acc, "mIoU": miou,
           "iou_per_class": {"pet": ious[0], "background": ious[1], "boundary": ious[2]},
           "history": hist, "train_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(BASE, f"seg_{tag}_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2)[:800])


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    import multiprocessing as _mp
    _mp.freeze_support()          # Windows 下多进程/DataLoader 需要
    main()
