# -*- coding: utf-8 -*-
"""实验三 训练脚本（CIFAR-10）
用法示例：
  python3 train_cls.py --model cbam --epochs 8
  python3 train_cls.py --model resnet18 --epochs 8
  python3 train_cls.py --model student --teacher ckpt/resnet18.pt --distill 1 --epochs 8
"""
import os, sys, json, time, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import (ResNetMini, ResNet18CIFAR, MobileStudent, count_params, count_flops)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(BASE), "data", "cifar", "cifar-10-batches-py")
FIG = os.path.join(BASE, "figs"); CKPT = os.path.join(BASE, "ckpt")
os.makedirs(FIG, exist_ok=True); os.makedirs(CKPT, exist_ok=True)
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1) * 255


def load_cifar():
    def unpickle(f):
        with open(os.path.join(DATA, f), "rb") as fh:
            return pickle.load(fh, encoding="bytes")
    xs, ys = [], []
    for i in range(1, 6):
        d = unpickle(f"data_batch_{i}")
        xs.append(d[b"data"]); ys.append(d[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, 32, 32).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    d = unpickle("test_batch")
    xt = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32)
    yt = np.array(d[b"labels"], dtype=np.int64)
    return x, y, xt, yt


def augment(xb):
    """随机裁剪(pad=4) + 水平翻转，输入为 0~255 的 float tensor"""
    xb = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (1,)).item(); j = torch.randint(0, 9, (1,)).item()
    xb = xb[:, :, i:i + 32, j:j + 32]
    flip = torch.rand(xb.size(0)) < 0.5
    xb[flip] = torch.flip(xb[flip], dims=[3])
    return xb


def build(model, teacher=None, distill=False):
    if model == "student":
        net = MobileStudent()
    elif model == "resnet18":
        net = ResNet18CIFAR()
    elif model == "ds":
        from models import DSBlock, ResNetMini as RM
        net = RM(10, channels=(32, 64, 128), blocks=(2, 2, 2), block=DSBlock)
    else:
        net = ResNetMini(10, channels=(32, 64, 128), blocks=(2, 2, 2), attn=model)
    return net


@torch.no_grad()
def evaluate(net, xt, yt, bs=500):
    net.eval(); correct = 0
    for i in range(0, len(xt), bs):
        xb = (torch.from_numpy(xt[i:i + bs]) - MEAN) / STD
        correct += (net(xb).argmax(1) == torch.from_numpy(yt[i:i + bs])).sum().item()
    return correct / len(xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="none")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--train_n", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--distill", type=int, default=0)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if sys.platform == "win32":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))   # Windows 上避免线程超额订阅

    x, y, xt, yt = load_cifar()
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(x))[:args.train_n]
    x, y = x[idx], y[idx]

    net = build(args.model)
    npar = count_params(net); macs, flops = count_flops(net)
    teacher = None
    if args.distill:
        teacher = ResNet18CIFAR()
        teacher.load_state_dict(torch.load(args.teacher, map_location="cpu"))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = int(np.ceil(len(x) / args.bs))
    total_steps = steps * args.epochs
    if total_steps >= 20:      # 步数太少时 OneCycleLR 会除零，退化为余弦退火
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.25)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, total_steps))
    tag = args.tag or (f"{args.model}_distill" if args.distill else args.model)

    hist = {"epoch": [], "train_loss": [], "train_acc": [], "test_acc": []}
    print(f"[{tag}] params {npar/1e6:.3f}M, FLOPs {flops/1e6:.2f}M, train {len(x)}")
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(x))
        tot = corr = 0; loss_sum = 0.0
        for s in range(0, len(x), args.bs):
            bidx = perm[s:s + args.bs]
            xb = torch.from_numpy(x[bidx.numpy()])
            xb = (augment(xb) - MEAN) / STD
            yb = torch.from_numpy(y[bidx.numpy()])
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(xb)
                kd = F.kl_div(F.log_softmax(logits / args.T, 1), F.softmax(tl / args.T, 1),
                              reduction="batchmean") * (args.T ** 2)
                loss = (1 - args.alpha) * loss + args.alpha * kd
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(yb); loss_sum += 1
            corr += (logits.argmax(1) == yb).sum().item()
        acc = evaluate(net, xt, yt)
        hist["epoch"].append(ep + 1); hist["train_loss"].append(tot / len(x))
        hist["train_acc"].append(corr / len(x)); hist["test_acc"].append(acc)
        print(f"  ep{ep+1}/{args.epochs} loss {tot/len(x):.4f} train {corr/len(x):.4f} test {acc:.4f} "
              f"({time.time()-t0:.0f}s)")

    torch.save(net.state_dict(), os.path.join(CKPT, f"{tag}.pt"))
    out = {"tag": tag, "model": args.model, "params": npar, "macs": macs, "flops": flops,
           "test_acc": hist["test_acc"][-1], "best_acc": max(hist["test_acc"]),
           "distill": bool(args.distill), "T": args.T, "alpha": args.alpha,
           "train_n": args.train_n, "epochs": args.epochs, "history": hist,
           "train_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(BASE, f"metrics_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(hist["epoch"], hist["train_loss"], "o-"); ax[0].set_title(f"{tag}: train loss")
    ax[1].plot(hist["epoch"], hist["train_acc"], "s-", label="train")
    ax[1].plot(hist["epoch"], hist["test_acc"], "^-", label="test")
    ax[1].set_title(f"{tag}: accuracy"); ax[1].legend(); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig3_curve_{tag}.png"), dpi=150); plt.close(fig)
    print("RESULT", json.dumps({k: out[k] for k in ("tag", "params", "flops", "test_acc", "train_seconds")}))


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    import multiprocessing as _mp
    _mp.freeze_support()          # Windows 下多进程/DataLoader 需要
    main()
