"""CubeEyeNet V1: cubic convolution with 21-point eye-shaped scanning.

立方卷积之眼 V1。每个 3×3×3 立方卷积核取 8 个角点、12 个棱中点与 1 个体心
（共 21 点），6 个面心权重恒为 0；每 3 个相邻输入通道构成一个立方体。
Cube-Eye V1: every 3×3×3 cubic kernel scans 8 corners, 12 edge centers and 1 body
center (21 points); the 6 face centers are fixed to zero.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = "CubeEyeNet_V1"


def cube_eye_mask():
    """Return the 3×3×3 binary eye mask (21 ones, 6 zeros)."""
    m = torch.zeros(3, 3, 3)
    for d in range(3):
        for h in range(3):
            for w in range(3):
                n_ext = sum(int(v in (0, 2)) for v in (d, h, w))
                # n_ext=3: corner (8); n_ext=2: edge center (12);
                # n_ext=0: body center (1); n_ext=1: face center (6, skipped)
                if n_ext in (0, 2, 3):
                    m[d, h, w] = 1.0
    return m


def _init_bn(bn):
    nn.init.constant_(bn.weight, 1.0)
    nn.init.constant_(bn.bias, 0.0)


class ECA(nn.Module):
    """Efficient Channel Attention with an adaptive 1-D convolution kernel."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        y = self.pool(x).squeeze(-1).transpose(-1, -2)
        y = self.sig(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y


class CubeEyeConv(nn.Module):
    """Cube-Eye convolution box: 21-point 3×3×3 scan + 1×1 pointwise mixing.

    The weight tensor has shape (g, 3, 3, 3) with g = c1 / 3. A grouped 2-D
    convolution is used so that each group scans one 3-channel cube.
    """

    def __init__(self, c1, c2, stride=1, act=True):
        super().__init__()
        assert c1 % 3 == 0, f"CubeEyeConv requires c1 % 3 == 0, got {c1}"
        g = c1 // 3
        self.groups = g
        self.stride = stride
        self.weight = nn.Parameter(torch.empty(g, 3, 3, 3))
        self.register_buffer("eye_mask", cube_eye_mask().view(1, 3, 3, 3))
        self.bn1 = nn.BatchNorm2d(g)
        self.act1 = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(g, c2, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU(inplace=True) if act else nn.Identity()
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.pw.weight, a=math.sqrt(5))
        _init_bn(self.bn1)
        _init_bn(self.bn2)

    def forward(self, x):
        w = self.weight * self.eye_mask
        y = F.conv2d(x, w, bias=None, stride=self.stride, padding=1, groups=self.groups)
        y = self.act1(self.bn1(y))
        y = self.act2(self.bn2(self.pw(y)))
        return y


class CubeEyeStem(nn.Module):
    """RGB cube stem: input 3 channels form one cube, stride 2."""

    def __init__(self, c2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c2, 3, 3, 3))
        self.register_buffer("eye_mask", cube_eye_mask().view(1, 3, 3, 3))
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        _init_bn(self.bn)

    def forward(self, x):
        y = F.conv2d(x, self.weight * self.eye_mask, bias=None, stride=2, padding=1)
        return self.act(self.bn(y))


class CubeEyeCSPBlock(nn.Module):
    """Residual two-branch Cube-Eye CSP block (c → c)."""

    def __init__(self, c):
        super().__init__()
        assert c % 6 == 0, f"CubeEyeCSPBlock requires c % 6 == 0, got {c}"
        ch = c // 2
        self.cv1 = CubeEyeConv(c, ch, stride=1)
        self.cv2 = CubeEyeConv(c, ch, stride=1)
        self.cv3 = CubeEyeConv(ch, ch, stride=1)
        self.cv4 = CubeEyeConv(ch, ch, stride=1)
        self.merge = CubeEyeConv(ch * 2, c, stride=1)
        self.eca = ECA(c)

    def forward(self, x):
        y = self.cv4(self.cv3(self.cv2(x)))
        y = self.eca(self.merge(torch.cat([self.cv1(x), y], dim=1)))
        return x + y


class CubeEyeSPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast with Cube-Eye convolutions."""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        assert c1 % 6 == 0
        c_ = c1 // 2
        self.cv1 = CubeEyeConv(c1, c_, 1, act=False)
        self.cv2 = CubeEyeConv(c_ * 4, c2, 1, act=True)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class StagePolicy(nn.Module):
    """Lightweight policy for the optional RL eye-gating interface.

    The interface is kept for compatibility with CubeEyeNet V2, but it is not
    sampled during the V1 experiments (forward mode is always "open").
    """

    def __init__(self, c, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 1.0)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        return self.fc2(F.relu(self.fc1(s))).squeeze(1)


class CubeEyeNetV1(nn.Module):
    """CubeEyeNet V1 classifier.

    forward modes:
      "open"   execute every cube block (used by all V1 experiments);
      "det"    deterministic gating p >= 0.5 (optional interface);
      "sample" Bernoulli sampling (optional interface).
    """

    def __init__(self, num_classes=6, dropout=0.1, widths=None):
        super().__init__()
        w1, w2, w3, w4 = widths if widths is not None else (72, 144, 288, 576)
        assert all(w % 6 == 0 for w in (w1, w2, w3, w4))
        self.widths = (w1, w2, w3, w4)
        self.stem = CubeEyeStem(w1)
        self.stage1 = CubeEyeCSPBlock(w1)
        self.down1 = CubeEyeConv(w1, w2, stride=2)
        self.stage2 = CubeEyeCSPBlock(w2)
        self.down2 = CubeEyeConv(w2, w3, stride=2)
        self.stage3 = CubeEyeCSPBlock(w3)
        self.down3 = CubeEyeConv(w3, w4, stride=2)
        self.sppf = CubeEyeSPPF(w4, w4, k=5)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(w4, num_classes)
        nn.init.normal_(self.head.weight, 0, 0.01)
        nn.init.constant_(self.head.bias, 0.0)
        # Optional RL eye-gating heads (retained interface; unused in V1 experiments).
        self.policies = nn.ModuleList([StagePolicy(w1), StagePolicy(w2), StagePolicy(w3)])

    def _gate(self, x, k, mode="open", actions=None):
        n = x.shape[0]
        if actions is not None:
            a = actions[:, k].float().to(x.device)
            p = torch.sigmoid(self.policies[k](x))
            return a, p
        if mode == "open":
            return torch.ones(n, device=x.device), None
        logit = self.policies[k](x)
        p = torch.sigmoid(logit)
        if mode == "det":
            a = (p >= 0.5).float()
        elif mode == "sample":
            a = (torch.rand_like(p) < p).float()
        else:
            raise ValueError(mode)
        return a, p

    def _run_stage(self, x, k, mode="open", actions=None, info=None):
        block = (self.stage1, self.stage2, self.stage3)[k]
        a, p = self._gate(x, k, mode, actions)
        if info is not None:
            info["actions"].append(a.detach())
            info["inputs"].append(x.detach())
            if p is not None:
                info["probs"].append(p.detach())
        if actions is None and mode == "open":
            return block(x)
        if float(a.min()) >= 1.0:
            return block(x)
        if float(a.max()) <= 0.0:
            return x
        y = block(x)
        return x + a.view(-1, 1, 1, 1) * (y - x)

    def forward(self, x, mode="open", actions=None, return_info=False):
        info = {"actions": [], "probs": [], "inputs": []} if return_info else None
        x = self.stem(x)
        x = self._run_stage(x, 0, mode, actions, info)
        x = self.down1(x)
        x = self._run_stage(x, 1, mode, actions, info)
        x = self.down2(x)
        x = self._run_stage(x, 2, mode, actions, info)
        x = self.down3(x)
        x = self.sppf(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        logits = self.head(x)
        if return_info:
            return logits, info
        return logits


def build_model(num_classes, dropout=0.1, drop_path=0.1):
    """Factory used by train.py (drop_path is accepted for a uniform API)."""
    return CubeEyeNetV1(num_classes=num_classes, dropout=dropout)


if __name__ == "__main__":
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(0)
    model = CubeEyeNetV1(num_classes=6).eval()
    n_param = sum(p.numel() for p in model.parameters())
    n_policy = sum(p.numel() for p in model.policies.parameters())
    n_boxes = sum(isinstance(m, CubeEyeConv) for m in model.modules()) + 1
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        out = model(torch.randn(1, 3, 224, 224))
    print(f"{MODEL_NAME}: params={n_param / 1e6:.3f} M (policy {n_policy}), GFLOPs={fc.get_total_flops() / 1e9:.3f}, "
          f"cube-eye boxes={n_boxes}, out={tuple(out.shape)}")