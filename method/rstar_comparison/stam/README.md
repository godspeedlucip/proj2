# STAM

相位 FDK 和同次扫描先验进入基于 SAM ViT-B 的时空注意力网络。图像域训练使用 RSTAR 配对体积，初始化需要 SAM ViT-B 权重。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1016/j.bspc.2025.108480)
- Python 导入使用 `from rstar_comparison.stam import STAM`。
- 运行入口为 `python -m rstar_comparison train --method stam`，其余参数和数据格式见[运行说明](../../README.md)。
