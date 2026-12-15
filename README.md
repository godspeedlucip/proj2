# RSTAR4D + FDA 联合训练

从本分支直接运行 `python train.py`。仓库包含 [RSTAR4D Stage II](rstar4d/models/official_stage2.py)、[FDA 域判别器与组合网络](alignment.py)、[联合训练循环](train.py)、[数据读取](study.py) 和公开的 Stage II 初始化权重。无需另行克隆 RSTAR。

默认选择 `--mode joint --scope full`，一轮训练同时学习 RSTAR 重建参数与 FDA 判别器。普通 Stage II 模型有 2,118,693 个可训练参数。需要复现最初只更新 144 个参数的实验时，显式选择 `--scope prior-only`。

## 快速验证

在本仓库根目录使用装好 PyTorch 的 Python 环境。依赖列在 [pyproject.toml](pyproject.toml)。

```shell
python -m pip install -e .
python -m unittest -v test_joint test_alignment
python train.py --help
```

[test_joint.py](test_joint.py) 会在临时目录生成小型模拟 TIFF，验证完整训练、断点续训和推理。测试无需真实扫描数据。没有旧实验产物时，只有 `test_paired_runs` 会跳过。

## 直接训练

以下三条命令分别展示可选起点。每次选择一种，使用新的输出目录。示例中的数据路径需替换为本地路径。

```shell
# 使用仓库已有的公开呼吸 CBCT 权重，联合训练完整 RSTAR 与 FDA
python train.py --public --source data/sim --cases series_a --target data/real/prior.tif --steps 200 --out runs/joint

# 从自己的 Stage II 心脏模型开始，清单每行一条训练序列
python train.py --checkpoint weights/heart.pt --source data/sim --case-list data/train.txt --target data/real/prior.tif --steps 2000 --out runs/heart

# 从随机初始化的 Stage II 开始，不需要预训练权重
python train.py --scratch --source data/sim --cases series_a series_b --target data/real/a.tif data/real/b.tif --out runs/scratch
```

- `--public` 使用仓库中 [checkpoints_Tetris2.pth](RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth)，按 SHA-256 核验，模型配置为 `official_v1`。
- `--checkpoint` 读取带 `state_dict`、`stage=2`、`model_profile`、`normalization` 和 `config.loss` 的 RSTAR4D 权重，沿用原模型的 STAM、PIDA 结构及辅助监督配置。含 STAM 的模型保留冻结的 SAM 参考模块。
- `--scratch` 使用 `pig_ordered_v1`，轴向与时间卷积均可训练。与公开初始化一样，默认用 `offset=0`、`scale=0.02` 对衰减系数归一化。示例步数仅用于演示。

## 输入约定

模拟训练需要分相 FDK、全扫描 Prior、逐相 GT 和有效掩膜。实测域只需未配对的全扫描 Prior。训练和验证请按动物或独立扫描划分。真实图像没有配对 GT 时，域损失下降不能证明重建更准确。

```text
data/sim/
  h_pair/series_a/
    reconstruction_config.json
    prior_image.tif
    phase_01_reconstruction.tif
    ...
  gt_direct_no_h/series_a/
    gt_config.json
    phase_01_gt.tif
    phase_01_gt_valid_mask.tif
    ...
data/real/prior.tif
```

`--source` 是含 `h_pair` 与 `gt_direct_no_h` 的根目录。`--cases` 或 UTF-8 `--case-list` 指定这两棵目录共有的序列相对路径。每个序列的相位从 01 连续编号，数量由 `phase_view_indices` 决定。几何、分相、标定哈希及造影参数会做一致性检查。配置字段见 [HCase](study.py) 和 [小型数据示例](test_joint.py)。

TIFF 按 Z、Y、X 排列，强度单位为 mm⁻¹。Prior 使用 float32，模拟 TIFF 需支持内存映射。每个序列内部各体积具有相同网格。训练在两域保留边缘及零基层号 112、170、210 附近的区域。输入尺寸需容纳图块及预留区域。实测 Prior 可提供多份，不能重复传入同一体积。

## 联合优化的位置

```text
模拟分相 FDK + 模拟 Prior → RSTAR 编码器、时空卷积、解码器 → 模拟重建损失
                            ↑ 共享 conv1
模拟 Prior + 零分相通道 ────┤
实测 Prior + 零分相通道 ────┘→ 两域特征 → WGAN-GP 判别器
```

[RSTARFDA](alignment.py) 在一个 PyTorch 模块中注册 `rstar` 和 `critic`，两者有独立的 Adam 优化器。每次 RSTAR 更新包含以下步骤。

1. 固定 RSTAR，用不同的模拟与实测 Prior 图块更新判别器。设 Δ 为模拟特征平均得分减实测特征平均得分，判别器最小化 `gp × 梯度惩罚 − Δ`。
2. 固定判别器参数，重新计算两域特征并保留对共享卷积的梯度。RSTAR 最小化 `重建损失 + weight × Δ`。重建损失用完整双通道输入更新全网。FDA 直接作用于共享的第一层空间编码块，后续时空卷积和解码器通过重建损失学习。
3. 推理只执行 RSTAR。输入形状为 `[B, 2, T, Z, Y, X]`，通道顺序为分相 FDK、全相共享 Prior。输出形状为 `[B, 1, T, Z, Y, X]`。

| 调整位置 | 默认值 | 用途 |
| --- | --- | --- |
| `--mode` | `joint` | `supervised` 只做监督训练，`paired` 从同一起点用相同监督图块分别训练两组 |
| `--scope` | `full` | `prior-only` 复现首层 Prior 通道微调 |
| `--lr` / `--critic-lr` | 0.0001 / 0.0001 | 分别控制 RSTAR 和判别器 |
| `--weight` / `--gp` | 0.01 / 10 | 对齐损失和梯度惩罚权重 |
| `--ncritic` / `--domain-batch` | 5 / 2 | 每步判别器更新次数和各域图块数 |
| `--depth` / `--side` | 8 / 64 | 图块尺寸为 8 × 64 × 64，深度为偶数，边长为 8 的倍数且至少为 16 |
| `--steps` / `--save-every` | 200 / 100 | 每组 RSTAR 更新总步数与保存间隔 |

保持原公开 SSIM 损失时，深度小于 11 的图块会触发 pytorch-msssim 的提示。此时 SSIM 跳过 Z 方向平滑，仍计算 XY 平滑。需要三维平滑时可选 `--depth 12` 并留意显存。

## 继续优化和推理

默认训练会生成下列文件。纯监督组使用 `supervised` 前缀。

- `aligned.last.pt` 保存 RSTAR、判别器、两个优化器、随机数状态、历史和训练设置。
- `aligned.pt` 仅包含兼容 RSTAR 推理的权重与元数据，可作为下一次 `--checkpoint` 的起点。
- `aligned.json` 记录每步损失、梯度范数与采样位置。`settings.json` 记录参数和数据路径。

```shell
# 恢复完整训练状态，从已保存的进度继续至总计 1000 步
python train.py --resume runs/joint/aligned.last.pt --steps 1000 --out runs/continued

# 调整学习率和 FDA 权重，使用已有重建参数开启一次新训练
python train.py --checkpoint runs/joint/aligned.pt --source data/sim --cases series_a --target data/real/prior.tif --lr 0.00002 --weight 0.005 --out runs/tuned

# 使用符合 RSTAR4D 数据规范的推理清单
python -m rstar4d infer --checkpoint runs/continued/aligned.pt --manifest data/infer.jsonl --split-name all --out runs/predictions --export tif
```

续训时沿用所选训练组的数据路径和参数，可通过 `--device` 切换设备。要换数据或优化参数，请改用推理权重启动新的优化器。推理清单的字段检查见 [contracts.py](rstar4d/data/contracts.py)。

## 对照实验与来源

只想比较 FDA 带来的增量时，选择 `--mode paired`。复现旧实验时加上 `--scope prior-only`。[evaluate.py](evaluate.py) 是针对原实验的单病例、双分相三组评估工具，要求原始 RAW、预览和外部方向测量脚本。`RSTAR_FDA_ROOT`、`RSTAR_FDA_VIEW`、`RSTAR_FDA_CASE` 分别指定实验根目录、预览根目录和病例相对路径。`RSTAR_FDA_RESULTS` 可指定旧的三组种子实验产物以便测试。

[audit_views.py](audit_views.py)、[replay.py](replay.py)、[factorial.py](factorial.py)、[summarize.py](summarize.py) 和 [figures.py](figures.py) 保留了原分相实验流程。重投影依赖本地标定包、原投影工具和 TIGRE。联合训练无需这些可选诊断依赖。

RSTAR 主干和公开权重沿用 [项目中的 Stage II 版本](https://github.com/godspeedlucip/proj2/tree/afc8dd445243ee42fcec44a3c244739b0b66340e)。FDA 部分复现 [FDA-Recon](https://doi.org/10.1016/j.media.2025.103928) 的 WGAN-GP 特征对齐机制，判别器、特征层和训练参数由本实验设定，未加入 Vision-LSTM。
