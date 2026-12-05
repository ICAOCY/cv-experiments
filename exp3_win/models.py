# -*- coding: utf-8 -*-
"""实验三 模型定义：注意力模块（SE / CBAM / ECA）、ResNet 基础块、深度可分离卷积网络、学生网络"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 注意力模块
class SEBlock(nn.Module):
    """Squeeze-and-Excitation：全局平均池化 -> 两层 FC -> sigmoid 通道权重"""

    def __init__(self, ch, r=16):
        super().__init__()
        hidden = max(ch // r, 4)
        self.fc = nn.Sequential(nn.Linear(ch, hidden, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(hidden, ch, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.fc(x.mean((2, 3)).view(b, c)).view(b, c, 1, 1)
        return x * w


class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        hidden = max(ch // r, 4)
        self.mlp = nn.Sequential(nn.Conv2d(ch, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, ch, 1, bias=False))
        self.sig = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * self.sig(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        a = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        return x * self.sig(self.conv(a))


class CBAM(nn.Module):
    """通道注意力 + 空间注意力串联"""

    def __init__(self, ch, r=16, k=7):
        super().__init__()
        self.ca = ChannelAttention(ch, r)
        self.sa = SpatialAttention(k)

    def forward(self, x):
        return self.sa(self.ca(x))


class ECABlock(nn.Module):
    """Efficient Channel Attention：用 1D 卷积代替 FC，跨通道交互"""

    def __init__(self, ch, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        y = x.mean((2, 3)).view(b, 1, c)
        y = self.sig(self.conv(y)).view(b, c, 1, 1)
        return x * y


ATTN = {"none": lambda c: nn.Identity(), "se": SEBlock, "cbam": CBAM, "eca": ECABlock}


# ---------------------------------------------------------------- 卷积块
class BasicBlock(nn.Module):
    """ResNet BasicBlock（CIFAR 版：3x3-3x3），可选嵌入注意力模块"""

    def __init__(self, cin, cout, stride=1, attn="none"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.attn = ATTN[attn](cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.attn(self.bn2(self.conv2(out)))   # 注意力施加在残差分支上
        return F.relu(out + self.short(x))


class DSBlock(nn.Module):
    """深度可分离卷积块（DW 3x3 + PW 1x1），结构与 BasicBlock 对应"""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.dw(x)))
        out = F.relu(self.bn2(self.pw(out)))
        return F.relu(out + self.short(x))


# ---------------------------------------------------------------- 网络
class ResNetMini(nn.Module):
    def __init__(self, num_classes=10, channels=(32, 64, 128), blocks=(2, 2, 2),
                 attn="none", block=BasicBlock):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, channels[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True))
        layers = []
        cin = channels[0]
        for i, (c, n) in enumerate(zip(channels, blocks)):
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(block(cin, c, stride, attn=attn) if block is BasicBlock else block(cin, c, stride))
                cin = c
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x, return_feat=False):
        x = self.body(self.stem(x))
        feat = x
        x = self.pool(x).flatten(1)
        out = self.fc(x)
        return (out, feat) if return_feat else out


class ResNet18CIFAR(nn.Module):
    """教师网络：标准 ResNet-18（CIFAR 变体，7x7 卷积换成 3x3）"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = ResNetMini(num_classes, channels=(64, 128, 256, 512), blocks=(2, 2, 2, 2), attn="none")

    def forward(self, x):
        return self.net(x)


class MobileStudent(nn.Module):
    """学生网络：MobileNet 风格的深度可分离卷积小网络"""

    def __init__(self, num_classes=10, width=(16, 32, 64, 96)):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]),
                                  nn.ReLU(inplace=True))
        blocks, cin = [], w[0]
        for c, s in zip(w[1:], [1, 2, 2]):
            blocks.append(DSBlock(cin, c, s)); cin = c
        self.body = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.body(self.stem(x))).flatten(1))


# ---------------------------------------------------------------- 统计
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_flops(model, input_size=(1, 3, 32, 32)):
    """统计乘加次数（MACs），按 1 MAC = 2 FLOPs 换算"""
    macs = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            oc, oh, ow = out.shape[1:]
            k = m.kernel_size[0] * m.kernel_size[1]
            macs[0] += oc * oh * ow * (m.in_channels // m.groups) * k
        elif isinstance(m, nn.Linear):
            macs[0] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_size))
    for h in hs:
        h.remove()
    return macs[0], macs[0] * 2
