# CubeEyeNet V1（立方卷积之眼 V1）/ CubeEyeNet V1

以 3×3×3 立方卷积核的 21 点“眼形”扫描为核心的轻量卷积网络：每个立方核只取 8 个角点、12 个棱中点与 1 个体心，6 个面心权重恒置 0；每 3 个相邻输入通道叠成一个立方体。

A lightweight network built on the 21-point “eye-shaped” scan of a 3×3×3 cubic kernel. Each cube samples 8 corners, 12 edge centers and 1 body center, with the 6 face centers fixed to zero; every 3 adjacent input channels form one cube.

- 出品方 / Publisher: 广州天权智能科技有限公司（Anseya for 广州天权智能科技有限公司）
- 许可证 / License: MIT（见 `../LICENSE`）
- 论文 / Paper: `paper/CubeEyeNet_V1_论文.docx`

---

## 中文说明

### 1. 立方卷积眼形扫描

设 3×3×3 立方核的坐标为 \((d,h,w)\in\{0,1,2\}^3\)。定义边界坐标数 \(n_{\mathrm{ext}}\) 为三个坐标中取边界值 0 或 2 的个数，则 21 点眼形掩码为

\[
M(d,h,w)=
\begin{cases}
1, & n_{\mathrm{ext}}\in\{0,2,3\}\\
0, & n_{\mathrm{ext}}=1
\end{cases}
\]

其计数为：角点 \(n_{\mathrm{ext}}=3\) 共 8 点；棱中点 \(n_{\mathrm{ext}}=2\) 共 12 点；体心 \(n_{\mathrm{ext}}=0\) 共 1 点；合计 21 点，而 \(n_{\mathrm{ext}}=1\) 的 6 个面心被丢弃。三层深度分布为 \(d=0\) 与 \(d=2\) 各 8 点、\(d=1\) 为 5 点；从正面叠合后非零位置形成“眼眶包围瞳孔”的眼形结构。

实现上，每 3 个相邻输入通道构成一个立方体，权重张量形状为 \((g,3,3,3)\)（\(g=c_1/3\)）。前向时权重与眼形掩码逐元素相乘，再通过 `F.conv2d(..., groups=g)` 走分组卷积路径一次完成 21 点扫描，无需三维卷积内核；随后经 BatchNorm、SiLU、1×1 逐点卷积（\(g\to c_2\)）、BatchNorm 与 SiLU 输出。相比稠密 3×3×3 核（27 点），有效乘加点减少到 21 点。

### 2. 网络结构

默认通道宽度为 (72, 144, 288, 576)，全部为 6 的倍数，以保证 CSP 半通道与立方分组整除。

| 阶段 | 模块 | 输出尺寸 |
|---|---|---|
| Stem | CubeEyeStem(3→72)，21 点立方核，stride 2 | 112×112 |
| Stage 1 | CubeEyeCSPBlock(72)（残差） | 112×112 |
| Down 1 | CubeEyeConv(72→144，stride 2) | 56×56 |
| Stage 2 | CubeEyeCSPBlock(144)（残差） | 56×56 |
| Down 2 | CubeEyeConv(144→288，stride 2) | 28×28 |
| Stage 3 | CubeEyeCSPBlock(288)（残差） | 28×28 |
| Down 3 | CubeEyeConv(288→576，stride 2) | 14×14 |
| SPPF | CubeEyeSPPF(576→576)，三级 5×5 MaxPool + 立方卷积融合 | 14×14 |
| Head | GAP → Dropout(0.1) → Linear(576→C) | C |

全网络共有 21 个立方卷积盒（含 3 通道 Stem 的立方核）。`CubeEyeCSPBlock` 的结构为：输入分成旁路 \(c_1=\) CubeEyeConv(c→c/2) 与主路 cv2→cv3→cv4（均为 c/2 立方卷积），两路拼接为 c 通道后经 CubeEyeConv(2·(c/2)→c) 融合与 ECA 通道注意力，最后与输入残差相加。`CubeEyeSPPF` 用三个串联最大池化扩大 14×14 特征图的多尺度上下文，再由立方卷积压缩。

网络保留了三个 stage 的可选 `StagePolicy` 眼动门控接口（与 CubeEyeNet V2 兼容），但 V1 的全部实验均为 `mode="open"`，所有立方卷积块都执行，不启用门控。参数量为 509,494（0.509 M），其中骨干 493,171、策略接口 16,323（占 3.2%）。

### 3. 训练与验证协议

- 数据集：NEU-CLS 热轧带钢表面缺陷（6 类，每类 300 张，共 1,800 张 224×224 RGB 图像）。
- 验证：全量分层 5 折交叉验证（`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`），每折训练 1,440 张、测试 360 张；使用最后一轮权重评估外折，不使用测试折早停或选模；5 折外折预测合并为 1,800 张 OOF 结果。
- 优化：AdamW（lr=1.5×10⁻³，weight decay=0.01），3 epoch warmup + cosine 退火，batch size 64，训练 30 epoch，label smoothing 0.1，Dropout 0.1，混合精度 fp16。
- 增强：随机旋转 ±10°、缩放 0.9～1.1、平移 ±5%、水平/垂直翻转（各 p=0.5）、亮度/对比度扰动、Random Erasing（p=0.25，面积 0.02～0.20，长宽比 0.3～3.3）。
- TTA：原图、水平翻转、垂直翻转、双向翻转 4 视图概率平均。
- 评价：Accuracy、Balanced Accuracy、Macro/Weighted F1、Cohen's κ、MCC、ROC-AUC(OvR macro)、AP(OvR macro)、NLL、Brier、ECE(15 bins)、逐类 P/R/F1/AUC、混淆矩阵；效率指标包括参数量、GFLOPs、fp32 权重体积、批 1 延迟（p50/p95）、批 32 吞吐与训练时间。

> 本目录的 `train.py` 是按上述配方实现的干净标准 PyTorch 训练脚本，使用 `torchvision` 在线增强与 `ImageFolder` 数据接口。论文中的数值来自原内部 GPU 缓存训练引擎（相同划分、模型与训练配方，RTX 2070 SUPER）；由于增强实现细节与硬件差异，重跑结果可能在统计波动范围内略有不同。

### 4. NEU-CLS 5 折结果

| 指标 | 数值 |
|---|---|
| 5 折平均准确率（均值±样本标准差） | **99.61% ± 0.42%** |
| 逐折准确率（fold 0～4） | 99.72%、100.00%、99.17%、100.00%、99.17% |
| OOF 准确率（1,800 张） | 99.61%（错 7 张） |
| OOF TTA 准确率 | 99.78%（错 4 张） |
| OOF Macro-F1 | 0.9961 |
| OOF Cohen's κ / MCC | 0.9953 / 0.9953 |
| OOF ROC-AUC（OvR macro） | 0.99998 |
| OOF AP（OvR macro） | 0.99991 |
| OOF NLL / Brier / ECE | 0.0997 / 0.0177 / 0.0866 |

效率（RTX 2070 SUPER，fp32）：

| 指标 | 数值 |
|---|---|
| 参数量 | 0.509 M（509,494，含 16,323 个策略接口参数；骨干 493,171） |
| 单图计算量 | 0.674 GFLOPs（1 MAC = 2 FLOPs） |
| fp32 权重体积 | 2.07 MB |
| 批 1 延迟 p50 / p95 | 8.88 ms / 11.61 ms |
| 批 32 吞吐 | 905 图·s⁻¹ |
| 单折训练时间 / 峰值显存 | 约 125 s / 3.88 GB |

### 5. 快速开始

数据目录采用标准 ImageFolder 结构：

```
NEU-CLS/
├── crazing/
├── inclusion/
├── patches/
├── pitted_surface/
├── rolled-in_scale/
└── scratches/
```

```bash
pip install -r ../requirements.txt
cd CubeEyeNet_V1

# 单模型前向与参数/算力自检（应输出 0.509 M、0.674 GFLOPs、21 个立方卷积盒）
python model.py

# 分层 5 折训练与全面评价
python train.py --data-dir /path/to/NEU-CLS --kfold 5 --epochs 30 --batch 64 --out-dir runs/cube_eye_v1_neu_k5
```

常用参数：`--fold 0` 只跑第 0 折；`--device cpu` 使用 CPU；`--no-tta` 关闭 TTA；`--workers` 设置 DataLoader 线程数。

### 6. 文件说明

| 文件 | 说明 |
|---|---|
| `model.py` | 网络定义（`CubeEyeNetV1`、`CubeEyeConv`、`CubeEyeStem`、`CubeEyeCSPBlock`、`CubeEyeSPPF`、`ECA`、`StagePolicy`）与 `build_model` 工厂 |
| `train.py` | 分层 K 折训练、TTA、全面指标与效率统计 |
| `paper/CubeEyeNet_V1_论文.docx` | 完整论文（架构、机理、实验与讨论） |
| `../requirements.txt` | 依赖列表 |
| `../LICENSE` | MIT 许可证 |

**命名约定**：文件 `model.py` 与类名 `CubeEyeNetV1` 均与论文一致；模块内部类名（`CubeEyeConv`、`CubeEyeStem`、`CubeEyeCSPBlock`、`CubeEyeSPPF`、`ECA`、`StagePolicy`）与 `state_dict` 键保持不变。

### 7. 许可

MIT License，Copyright (c) 2026 Anseya, Guangzhou Tianquan Intelligent Technology Co., Ltd.（广州天权智能科技有限公司）。

---

## English

### 1. The 21-Point Cube-Eye Scan

Let \((d,h,w)\in\{0,1,2\}^3\) index a 3×3×3 cubic kernel. Define \(n_{\mathrm{ext}}\) as the number of coordinates equal to a boundary value 0 or 2. The 21-point eye mask is

\[
M(d,h,w)=
\begin{cases}
1, & n_{\mathrm{ext}}\in\{0,2,3\}\\
0, & n_{\mathrm{ext}}=1
\end{cases}
\]

There are 8 corners (\(n_{\mathrm{ext}}=3\)), 12 edge centers (\(n_{\mathrm{ext}}=2\)), and 1 body center (\(n_{\mathrm{ext}}=0\)), totaling 21 points; the 6 face centers (\(n_{\mathrm{ext}}=1\)) are discarded. Across depth layers, \(d=0\) and \(d=2\) contain 8 points each and \(d=1\) contains 5 points. Overlaid from the front, the non-zero positions form an “eye socket + pupil” pattern.

In practice, every 3 adjacent input channels form one cube and the weight tensor has shape \((g,3,3,3)\) with \(g=c_1/3\). In the forward pass the weights are multiplied element-wise by the eye mask and scanned in one grouped convolution `F.conv2d(..., groups=g)`, so no 3-D convolution kernel is needed. The result then passes through BatchNorm, SiLU, a 1×1 pointwise convolution (\(g\to c_2\)), BatchNorm and SiLU. Compared with a dense 3×3×3 kernel (27 points), the effective number of multiply-add points drops to 21.

### 2. Architecture

Default channel widths are (72, 144, 288, 576), all multiples of 6 so that the CSP half-width and cube grouping divide evenly.

| Stage | Module | Output size |
|---|---|---|
| Stem | CubeEyeStem(3→72), 21-point cube kernel, stride 2 | 112×112 |
| Stage 1 | CubeEyeCSPBlock(72) (residual) | 112×112 |
| Down 1 | CubeEyeConv(72→144, stride 2) | 56×56 |
| Stage 2 | CubeEyeCSPBlock(144) (residual) | 56×56 |
| Down 2 | CubeEyeConv(144→288, stride 2) | 28×28 |
| Stage 3 | CubeEyeCSPBlock(288) (residual) | 28×28 |
| Down 3 | CubeEyeConv(288→576, stride 2) | 14×14 |
| SPPF | CubeEyeSPPF(576→576): three serial 5×5 max-pools + cube convolution fusion | 14×14 |
| Head | GAP → Dropout(0.1) → Linear(576→C) | C |

The full network contains 21 cube-eye convolution boxes, including the 3-channel cube stem. In `CubeEyeCSPBlock`, the input is split into a bypass `CubeEyeConv(c→c/2)` and a main path cv2→cv3→cv4 (all c/2 cube convolutions); the two paths are concatenated to c channels, fused by `CubeEyeConv(2·(c/2)→c)` with ECA, and added to the input. `CubeEyeSPPF` extends the 14×14 feature map with three serial max-pools and compresses it with cube convolutions.

The network retains an optional `StagePolicy` interface on the three stages for compatibility with CubeEyeNet V2, but all V1 experiments run with `mode="open"`: every cube block is executed and no gating is sampled. Total parameters are 509,494 (0.509 M), of which 493,171 are backbone parameters and 16,323 (3.2%) are the policy interface.

### 3. Training and Validation Protocol

- Dataset: NEU-CLS hot-rolled strip-steel surface defects (6 classes, 300 images per class, 1,800 224×224 RGB images).
- Validation: stratified 5-fold cross-validation over the full dataset (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`); each fold uses 1,440 training and 360 test images. Final-epoch weights are evaluated on the outer fold; no early stopping or model selection on the test fold is used. OOF predictions cover all 1,800 images.
- Optimization: AdamW (lr=1.5×10⁻³, weight decay=0.01), 3-epoch warmup + cosine decay, batch size 64, 30 epochs, label smoothing 0.1, dropout 0.1, fp16 mixed precision.
- Augmentation: random rotation ±10°, scale 0.9–1.1, translation ±5%, horizontal/vertical flips (p=0.5 each), brightness/contrast jitter, and Random Erasing (p=0.25, area 0.02–0.20, ratio 0.3–3.3).
- TTA: average softmax probabilities over four views (identity, horizontal flip, vertical flip, both flips).
- Metrics: accuracy, balanced accuracy, macro/weighted F1, Cohen's κ, MCC, ROC-AUC (OvR macro), AP (OvR macro), NLL, Brier, ECE (15 bins), per-class P/R/F1/AUC, confusion matrix, plus parameters, GFLOPs, fp32 weight size, batch-1 latency (p50/p95), batch-32 throughput and training time.

> `train.py` in this folder is a clean reference implementation of the same recipe using standard PyTorch and torchvision online augmentation on ImageFolder data. Values reported in the paper were produced by the original internal GPU-cached training engine under the same splits, model and recipe on an RTX 2070 SUPER; reruns may differ slightly within statistical variation due to augmentation implementation details and hardware.

### 4. NEU-CLS 5-Fold Results

| Metric | Value |
|---|---|
| 5-fold mean accuracy (mean ± sample std) | **99.61% ± 0.42%** |
| Per-fold accuracy (folds 0–4) | 99.72%, 100.00%, 99.17%, 100.00%, 99.17% |
| OOF accuracy (1,800 images) | 99.61% (7 errors) |
| OOF TTA accuracy | 99.78% (4 errors) |
| OOF macro-F1 | 0.9961 |
| OOF Cohen's κ / MCC | 0.9953 / 0.9953 |
| OOF ROC-AUC (OvR macro) | 0.99998 |
| OOF AP (OvR macro) | 0.99991 |
| OOF NLL / Brier / ECE | 0.0997 / 0.0177 / 0.0866 |

Efficiency (RTX 2070 SUPER, fp32):

| Metric | Value |
|---|---|
| Parameters | 0.509 M (509,494, including 16,323 policy-interface parameters; backbone 493,171) |
| GFLOPs per image | 0.674 (1 MAC = 2 FLOPs) |
| fp32 weight size | 2.07 MB |
| Batch-1 latency p50 / p95 | 8.88 ms / 11.61 ms |
| Batch-32 throughput | 905 img/s |
| Training time per fold / peak memory | about 125 s / 3.88 GB |

### 5. Quick Start

Expected ImageFolder layout:

```
NEU-CLS/
├── crazing/
├── inclusion/
├── patches/
├── pitted_surface/
├── rolled-in_scale/
└── scratches/
```

```bash
pip install -r ../requirements.txt
cd CubeEyeNet_V1

# Model forward pass and parameter/FLOP self-check (0.509 M, 0.674 GFLOPs, 21 cube-eye boxes)
python model.py

# Stratified 5-fold training and comprehensive evaluation
python train.py --data-dir /path/to/NEU-CLS --kfold 5 --epochs 30 --batch 64 --out-dir runs/cube_eye_v1_neu_k5
```

Useful options: `--fold 0` runs only fold 0; `--device cpu` forces CPU; `--no-tta` disables TTA; `--workers` sets DataLoader workers.

### 6. Files

| File | Description |
|---|---|
| `model.py` | Network definition (`CubeEyeNetV1`, `CubeEyeConv`, `CubeEyeStem`, `CubeEyeCSPBlock`, `CubeEyeSPPF`, `ECA`, `StagePolicy`) and `build_model` factory |
| `train.py` | Stratified K-fold training, TTA, comprehensive metrics and efficiency statistics |
| `paper/CubeEyeNet_V1_论文.docx` | Full paper (architecture, mechanism, experiments and discussion) |
| `../requirements.txt` | Dependencies |
| `../LICENSE` | MIT license |

**Naming**: the file `model.py` and class name `CubeEyeNetV1` follow the paper; internal class names (`CubeEyeConv`, `CubeEyeStem`, `CubeEyeCSPBlock`, `CubeEyeSPPF`, `ECA`, `StagePolicy`) and `state_dict` keys are unchanged.

### 7. License

MIT License, Copyright (c) 2026 Anseya, Guangzhou Tianquan Intelligent Technology Co., Ltd.