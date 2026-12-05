# -*- coding: utf-8 -*-
"""实验三：Grad-CAM 注意力热力图（作用于最后一个 stage 的卷积输出）"""
import os, sys, json, pickle
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ResNetMini, MobileStudent
from train_cls import load_cifar, MEAN, STD

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figs"); CKPT = os.path.join(BASE, "ckpt")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def gradcam(net, x, cls=None):
    """返回 (heatmap, 预测类别)"""
    net.eval()
    feats = {}

    def hook(m, i, o):
        feats["a"] = o
        o.retain_grad()

    target_layer = net.body[-1]
    h = target_layer.register_forward_hook(hook)
    logits = net(x)
    h.remove()
    if cls is None:
        cls = logits.argmax(1).item()
    net.zero_grad()
    logits[0, cls].backward()
    g = feats["a"].grad.mean((0, 2, 3))  # 每个通道的梯度全局平均
    a = feats["a"][0]                    # C,H,W
    cam = F.relu((g[:, None, None] * a).sum(0)).detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, cls


def main():
    x, y, xt, yt = load_cifar()
    picks = {}
    for c in range(10):
        picks[c] = np.where(yt == c)[0][0]
    idxs = [picks[c] for c in [0, 3, 7, 8, 9]]
    imgs = torch.from_numpy(xt[idxs])
    norm = (imgs - MEAN) / STD

    models = {}
    for tag, build in [("none", lambda: ResNetMini(10, attn="none")),
                       ("se", lambda: ResNetMini(10, attn="se")),
                       ("cbam", lambda: ResNetMini(10, attn="cbam")),
                       ("eca", lambda: ResNetMini(10, attn="eca"))]:
        p = os.path.join(CKPT, f"{tag}.pt")
        if os.path.exists(p):
            m = build(); m.load_state_dict(torch.load(p, map_location="cpu")); models[tag] = m
    if not models:
        print("没有找到已训练权重，先运行 train_cls.py"); return

    fig, axes = plt.subplots(len(models), len(idxs) + 1, figsize=(3 * (len(idxs) + 1), 2.9 * len(models)))
    for r, (tag, net) in enumerate(models.items()):
        axes[r, 0].set_ylabel(tag)
        for j, i in enumerate(idxs):
            cam, cls = gradcam(net, norm[j:j + 1])
            img = xt[idxs[j]].transpose(1, 2, 0).astype(np.uint8)
            heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (32, 32))), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            overlay = np.uint8(0.55 * img + 0.45 * heat)
            if r == 0:
                axes[r, j + 1].set_title(f"{CLASSES[cls]} ({'pred'})", fontsize=9)
            axes[r, j + 1].imshow(cv2.resize(overlay, (128, 128), interpolation=cv2.INTER_NEAREST))
            axes[r, j + 1].axis("off")
        axes[r, 0].axis("off")
        axes[r, 0].text(0.5, 0.5, tag, ha="center", va="center", fontsize=14, rotation=90)
    fig.suptitle("Grad-CAM: where each model looks (32x32 CIFAR images upscaled)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_6_gradcam.png"), dpi=160); plt.close(fig)
    print("saved gradcam figure")


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    import multiprocessing as _mp
    _mp.freeze_support()          # Windows 下多进程/DataLoader 需要
    main()
