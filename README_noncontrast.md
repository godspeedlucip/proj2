# 无造影剂心脏重建

在 `get_data` 目录运行。四个平扫入口均只选择 `Heart_without_contrast_back` 或 `Heart_without_contrast_stomach`。原有 `generate_round1_contrast_*.py` 继续处理增强扫描。文件名中的 round1 延续项目命名，轮次由 `--round-root` 指定，支持第一至第六轮。

## 一次生成 Prior、稀疏图和 GT

在服务器上进入 `get_data` 分支的仓库根目录。将另行提供的 `get_data_noncontrast_local.zip` 解压到这里，例如运行 `python -m zipfile -e ../get_data_noncontrast_local.zip .`。确认 `settings/noncontrast_local/` 中有 `noncontrast_pairs.json`、`cycle.csv` 和六轮共 12 张配置表。该目录由 Git 忽略。请将逐例配准、标定和影像保留在本地。

需要 NumPy、SciPy、nibabel、tifffile、OpenCV，正投影与 FDK 还需要兼容 CUDA 的 CT TIGRE 环境。下面的命令只处理第一轮一例，请按服务器实际目录调整输入和输出路径。

```bash
python generate_round1_noncontrast_recon.py --round-root ../data/pig/AHFP-Round-1 --series Stent_5_7607/Heart_without_contrast_back --list
python generate_round1_noncontrast_recon.py --round-root ../data/pig/AHFP-Round-1 --series Stent_5_7607/Heart_without_contrast_back --output-root ../outputs/round1_noncontrast --with-gt
```

命令行默认生成 Prior 和十相分相 FDK。加 `--with-gt` 后，十个相位各正投影 600 个视角，GT 使用当相全部投影，分相 FDK 与混相 Prior 复用各相对应视角。无需再执行单独 GT 入口。输出目录为 `<output-root>/Stent_5_7607/Heart_without_contrast_back/`。不同轮次用各自的输出根目录。

在其他 Python 脚本中也可以直接调用。此函数默认同时生成 GT，传 `with_gt=False` 只生成 Prior 和分相 FDK。

```python
from generate_round1_noncontrast_recon import reconstruct_without_contrast

folder = reconstruct_without_contrast(
    round_root="../data/pig/AHFP-Round-1",
    output_root="../outputs/round1_noncontrast",
    series="Stent_5_7607/Heart_without_contrast_back",
    with_gt=True,
)
print(folder / "prior_image.tif")
print(folder / "phase_01_reconstruction.tif")
print(folder / "phase_01_gt.tif")
```

如果从项目根目录导入，使用 `from get_data.generate_round1_noncontrast_recon import reconstruct_without_contrast`，相对数据路径按调用时的工作目录填写。

## 分开执行

| 入口 | 默认输出 |
|---|---|
| generate_round1_noncontrast_recon.py | prior_image 与 phase_XX_reconstruction，可加 --with-gt |
| generate_round1_noncontrast_gt.py | phase_XX_gt 为全角度 Hann FDK，另含 phase_XX_gt_valid_mask |
| generate_round1_noncontrast_gt_direct.py | phase_XX_gt 为直接重采样 CT，另含 phase_XX_gt_valid_mask。与全角度 GT 分目录保存 |
| generate_round1_noncontrast_mask.py | phase_XX_mask 为原平扫标注的最近邻重采样，仅输出有标注的相位 |

```bash
python generate_round1_noncontrast_gt.py --round-root ../data/pig/AHFP-Round-1 --output-root ../outputs/round1_noncontrast_gt --series Stent_5_7607
python generate_round1_noncontrast_gt_direct.py --round-root ../data/pig/AHFP-Round-1 --output-root ../outputs/round1_noncontrast_direct --series Stent_5_7607
python generate_round1_noncontrast_mask.py --round-root ../data/pig/AHFP-Round-1 --output-root ../outputs/round1_noncontrast_mask --series Stent_5_7607
```

- `--series` 支持多个猪号或相对路径。省略时遍历该轮本地已有的平扫。一个猪号可能匹配两种体位，指定完整相对路径可限定为一个序列。
- `--list` 只检查配准、源图像头信息、配置和视角，不用 GPU。默认从 `settings/noncontrast_local/` 读取配置。该目录不存在时，兼容已有项目的 `settings/heart_only/`。公开仓库中的示例表缺少本流程需要的几何信息。可传 `--settings-csv`、`--calibration-csv`、`--cycle-csv`，指定 settings 文件后，其余 CSV 默认在同目录查找。
- `--output-format` 可用 tif、nii 或 both。默认 tif。已完成且配置与文件大小一致的结果会跳过。用 `--overwrite` 重算。中途失败时重新执行该命令，会重算未完成的序列。清单按入口分别保存为 noncontrast_*_manifest.json。
- GT、直接重采样和掩膜均可指定 `--recon-root` 核对分相重建。掩膜还可指定 `--gt-root` 和 `--phase 1`。同一目录下的 GT 与直接重采样文件名相同，因此分开指定输出根目录。
- 使用默认配置目录下 `noncontrast_pairs.json` 中的刚体变换。每个病例运行前核对 FinalTransformation.txt、CT 的原始轴向和间距。处理只需平扫 CT 和该变换文件，导出掩膜还需平扫侧原始标注。
- `--list` 输出的 `review` 非空时，该序列的标签一致性待复核。批量重建默认报告这些病例并继续处理其他病例，最终退出码非零。复核后可对指定病例加 `--allow-review`。
- 用 With 行读取原有心脏中心、唯一缩放和扫描几何。存在 Without 行时同步检查其原平扫中心和缩放。平扫强度只使用 Without 行的多项式，没有平扫拟合时用恒等映射，`--no-calibration` 关闭强度映射并保留几何。优先使用平扫专用金属裁剪清单，清单不在服务器时在平扫上重新判定体外金属并填成 −1000 HU。
- 输出为 288 × 288 × 256，ZYX 数组形状 (256,288,288)。等距 0.456449 mm，体数据单位为 mm⁻¹。仅正投影输入将 XY 加密到 0.2282245 mm。十相按 cycle.csv 组装 600 个视角，峰值用第 10 相。模拟使用 interpolated 正投影、探测器对称填充和 Hann FDK。平扫流程不加载增强侧的浓度或噪声模型。

CPU 测试可用 `python -m pytest -q tests/test_noncontrast.py`。
