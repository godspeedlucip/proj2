# RSTAR4D + FDA

本实验借鉴 [FDA-Recon](https://doi.org/10.1016/j.media.2025.103928) 的 WGAN-GP 特征对齐思路，用有标签的模拟数据和无需配对的实测 Prior 微调 RSTAR4D Stage II。判别器、对齐位置和训练参数由本实验设定。实现范围限于特征对齐，未引入 Vision-LSTM。

[对齐模块](alignment.py) · [训练](train.py) · [数据读取](study.py) · [测试](test_alignment.py) · [原工程说明](https://github.com/godspeedlucip/proj2/blob/afc8dd445243ee42fcec44a3c244739b0b66340e/README-training.md)

## 运行

本分支只包含 FDA 实验脚本。网络、公开权重和推理入口来自 [restar-pida 主干](https://github.com/godspeedlucip/proj2/tree/afc8dd445243ee42fcec44a3c244739b0b66340e)。在本分支根目录执行下面的命令，将主干放在相邻的 `RSTAR-pida` 目录并安装到当前 Python 环境。

```shell
git clone --single-branch --branch restar-pida https://github.com/godspeedlucip/proj2.git ../RSTAR-pida
python -m pip install -e ../RSTAR-pida
python test_alignment.py
python train.py --help
```

已有主干时可以跳过克隆，将环境变量 `RSTAR_FDA_CODE` 设为包含 `rstar4d/` 和 `RSTAR/` 的主干目录，并用 `python -m pip install -e` 安装该目录。训练也可通过 `--code` 单独指定主干路径。

基础测试使用主干中的公开 Stage II 权重，检查判别器梯度、训练参数范围、10 相及 11 相前向和 STAM + PIDA v1 接口。三组训练记录的核验在提供实验产物后运行。

## 输入

- `--source` 指向包含 `h_pair` 与 `gt_direct_no_h` 的模拟数据根目录。`--cases` 接受一个或多个共同的相对序列路径。训练和留出数据按动物划分。
- `--target` 接受一个或多个独立实测 Prior TIFF，无需真实 GT。体积按 Z、Y、X 排列，尺寸为 256 × 288 × 288，衰减系数单位为 mm⁻¹。Prior 使用 float32，模拟数据应支持 tifffile 内存映射。
- 下方示例使用 `series_a` 代指相对路径。每个序列包含十个相位，文件名中的 `01` 依次取到 `10`。两份配置要记录一致的视角归属、几何、序列、标定哈希与增强参数，字段见 [HCase](study.py)。

```text
data/sim/
  h_pair/series_a/
    reconstruction_config.json
    prior_image.tif
    phase_01_reconstruction.tif
  gt_direct_no_h/series_a/
    gt_config.json
    phase_01_gt.tif
    phase_01_gt_valid_mask.tif
data/real/prior.tif
```

## 对照训练

选择一个起点和空的输出目录。第一条命令使用公开的呼吸 CBCT 权重。第二条使用用户提供的版本化心脏 Stage II 权重。

```shell
python train.py --public --source data/sim --cases series_a --target data/real/prior.tif --out runs/fda-public
python train.py --checkpoint weights/heart.pt --source data/sim --cases series_a --target data/real/prior.tif --out runs/fda-heart
```

两种起点均输出 `supervised.pt` 和 `aligned.pt`。两组从同一初始权重出发，使用相同的监督图块与参数掩膜。评估 FDA 的增量作用时比较这两个文件。默认随机种子为 2026，训练 200 步，每步更新判别器 5 次，梯度惩罚系数为 10，对齐损失系数为 0.01。训练时两域均避开以零基索引 112、170、210 为中心的留出区域。

1. 监督路径用完整的分相 FDK 和 Prior 计算重建损失。
2. 对齐路径将分相通道置零，由同一个 `conv1` 提取两域的 Prior 特征。训练判别器时切断到主干的梯度，训练主干时保留两域特征的梯度。
3. 只有 `conv1.conv1.weight` 中 Prior 输入对应的 144 个参数可以更新。其他参数冻结。独立脚本会拒绝带额外 Prior 监督损失的检查点，保留这些损失需要在原训练器中接入 [alignment.py](alignment.py)。

## 推理

输出权重只供推理使用，包含原模型参数与归一化信息。推理使用双通道输入，无需判别器。准备好[原工程要求的清单](https://github.com/godspeedlucip/proj2/blob/afc8dd445243ee42fcec44a3c244739b0b66340e/README-training.md)后运行以下命令。

```shell
python -m rstar4d infer --checkpoint runs/fda-public/aligned.pt --manifest data/infer.jsonl --split-name all --out runs/predictions --export tif
```

全局先验校正模型与主干权重哈希绑定。主干改变后要重新拟合校正模型并更新依赖旧预测的缓存。

## 原实验的可选诊断

这些脚本依赖本地扫描与标定目录。常规训练和推理只需上文列出的输入。仓库不提供实测影像、扫描几何文件、心脏权重或实验结果。

| 环境变量 | 用途 |
| --- | --- |
| `RSTAR_FDA_ROOT` | 含 `data/真实数据`、`get_data` 和 `proj` 的实验根目录，默认取本仓库的上一级目录 |
| `RSTAR_FDA_VIEW` | 含 `cycle1/prior.tif` 和两套分相的 `slices` 预览目录，默认取实验根目录下的 `data/viewer_all_z` |
| `RSTAR_FDA_CASE` | 原单病例实验的相对序列路径，也可作为训练时 `--cases` 的默认值 |
| `RSTAR_FDA_RESULTS` | 配对测试读取的目录，包含 `pilot`、`seed2027` 和 `seed2028`，默认取 `results` |

- [evaluate.py](evaluate.py) 对比基线、纯监督和加入 FDA 的模型。需要原实验的 H 数据、分相 RAW、预览图，以及 `proj/RSTAR-OSCNet/directions.py` 与其几何标定数据。两套分相来自同一次实测扫描，不能视为独立测试病例。
- [audit_views.py](audit_views.py) 和 [replay.py](replay.py) 用于核对投影归属与重建方向谱。需要原投影归档、分相表、源 CT、标定包、pydicom、TIGRE 和原 `get_data` 投影工具。
- [factorial.py](factorial.py) 在重投影结果上比较分相与对齐两项因素。[summarize.py](summarize.py) 汇总三个种子，[figures.py](figures.py) 用 Matplotlib 和中文字体生成实验图。

实验输出含本地路径、序列信息和预测数组。请将输出留在已忽略的 `runs/` 或 `results/` 中。
