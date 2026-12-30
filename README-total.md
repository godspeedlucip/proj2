# 编码器 PIDA 版 RSTAR

完整模型使用 Junyun 2026-12-30 的两步训练流程。先训练 `SP`，然后用它的末轮权重训练 `SPM`。代码和配置均在本分支内，运行时无需将其他实验目录加入 `PYTHONPATH`。

| 模块 | 实现与作用 |
| --- | --- |
| RSTAR | [Stage II](rstar4d/models/official_stage2.py) 接收逐相位 FDK 与静态先验，输入轴序为 B、C、T、Z、Y、X。 |
| PIDA | [编码器](rstar_total/encoder.py) 在 `conv1`、`conv2`、`conv3` 的残差输出上分别加入[可变形注意力](rstar_total/attention.py)的结果。每一级增强特征同时进入下采样和跳接。 |
| STAM | [联合时空模块](rstar4d/models/stam.py) 位于 `conv4` 残差块后、`conv5` 上采样前。 |
| MARVEL | [图像域校正](rstar_total/marvel.py)包含三个精细分支、一个粗分支和两个各向异性分支。[网络参数](rstar_total/marvel_options.json)和[融合参数](rstar_total/fusion.json)随包安装。 |

## 安装与快速检查

本地复核环境为 Linux、Python 3.10、PyTorch 2.3.1、Triton 2.3.1、NumPy 1.26.4 和 Blosc2 4.1.2。训练使用支持 BF16 的单张 NVIDIA GPU。CPU 测试走 PyTorch 匹配路径，GPU 上满足形状要求的 BF16 特征走 [Triton 内核](rstar_total/triton_match.py)。

```bash
python -m pip install -e '.[total]'
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m unittest -v tests.test_total
```

测试使用合成输入，覆盖三处 PIDA 的下采样与跳接、STAM 顺序、六个 MARVEL 分支的梯度以及小体积整卷推理。测试无需下载数据或权重。

## 直接推理

完整的 `SPM` 断点包含前级与六个 MARVEL 分支的参数。加载时按名称和形状严格匹配，并核对参数哈希。支持 12 月 29 日 Junyun 的 `SPM` 断点。单独的 `SP` 权重只包含前级。仓库中原有的 Tetris 示例权重不能替代完整断点。

[推理入口](rstar_total/infer.py)接收两个 NumPy 文件。逐相位 FDK 的形状为 `[10,Z,Y,X]`，静态先验为 `[Z,Y,X]`，二者均为 mm⁻¹。输出是相同网格的十相位 float32 数组，单位为 mm⁻¹。下例的体素间距是示例值，运行时按实际扫描的 Z、Y、X 间距填写，单位为毫米。先用 `nvidia-smi` 确认空闲物理卡，再设置 `GPU`。

```bash
GPU=0
CUDA_VISIBLE_DEVICES="$GPU" python -m rstar_total.infer \
  runs/rstar-total/full/SPM/final.pt cbct.npy prior.npy prediction.npy \
  --spacing 0.4 0.5 0.5
```

前级默认使用 32 × 128 × 128 的高斯加权滑窗，重叠一半。MARVEL 按五个目标相位分批，使用偏移窗口，默认保存网络直接输出。`--edge-filter` 可额外应用固定边缘滤波。`--device cpu --tile 12 16 16` 可用于缩小的合成数据检查，改变窗口大小可能影响结果。物理域评分见 [image_scores.py](rstar_total/image_scores.py)。

## 从头训练 SP，再训练 SPM

[训练入口](rstar_total/train.py)沿用 20 秒颗粒噪声实验的固定数据协议。准备工作包括以下两项。

- 将已生成的 Junyun 20 秒 NC_PG_1 数据放在 `RSTAR_DATA` 下。目录包含 `index/{plan.json,scan_split.json,verification.json,train.jsonl}`，以及每个 `b2nd/<case_id>/` 下的 `case.json`、`cbct.b2nd`、`prior.b2nd`、`target.b2nd`、`valid_mask.b2nd`。原划分为 47 个训练扫描和 13 个留出扫描，每次扫描为 10 × 300 × 288 × 288。数据检查核对原划分摘要、网格、掩膜和文件校验值。
- 在 `RSTAR_WEIGHTS` 下放置 `sam_vit_b_01ec64.pth`、`vgg16-397923af.pth` 和 `vgg19-dcbb9e9d.pth`。也可分别设置 `RSTAR_SAM`、`RSTAR_VGG16`、`RSTAR_VGG19`。原始影像、训练数据、预训练初始化文件和实验断点均需另备。

从仓库根目录运行。每组使用独立的短训和正式断点。训练器会检查短训记录、初始参数和数据签名，请保留 Python 断言。

```bash
set -e
export RSTAR_DATA="$PWD/data/heart_main_junyun_20s"
export RSTAR_WEIGHTS="$PWD/weights"
export RSTAR_OUT="$PWD/runs/rstar-total"
export OMP_NUM_THREADS=2 BLOSC_NTHREADS=1
CUDA_VISIBLE_DEVICES="" python -m rstar_total.inputs
CUDA_VISIBLE_DEVICES="" python -m rstar_total.check_reader
CUDA_VISIBLE_DEVICES="" python -m rstar_total.preflight

nvidia-smi
GPU=0
for job in SP SPM
do
  CUDA_VISIBLE_DEVICES="$GPU" python -m rstar_total.train "$job" --smoke
  CUDA_VISIBLE_DEVICES="$GPU" python -m rstar_total.train "$job"
done
```

- **SP** 从随机初始化的 Stage II 开始联合训练。SAM 与 VGG19 固定，VGG16 查询和键编码器参与训练。每轮 256 个十相位块，使用三种空间尺寸。损失包括 L1、3 倍 MSE、0.1 倍物理域 SSIM 损失和 0.05 倍时间差分 L1。学习率按[训练损失平台期](rstar_total/schedule.py)调整。
- **SPM** 严格加载 `full/SP/final.pt`，前级全程保持评估模式，仅优化六个 MARVEL 分支，共 5 轮。每轮核对前级哈希，保存模型、优化器与随机数状态。
- **续训** 前检查组目录下的 `pid` 和 `last.pt`，确保同一组没有运行中的进程。中断的正式任务可在相同代码、数据和输出目录下用 `CUDA_VISIBLE_DEVICES="$GPU" python -m rstar_total.train SPM --resume` 恢复。日志位于 `full/<组名>/metrics.jsonl`。独立包重新计算了源码签名，旧实验断点可用来推理，旧目录不能直接跨版本续训。
- **消融** 可单独运行 `S`、`P` 和 `M`。`M` 需要另备对应 RSTAR 基线的完整训练目录和校验日志，通过 `RSTAR_BASELINE` 指向该基线的 `full` 目录。完整组合 `SP → SPM` 无此依赖。
