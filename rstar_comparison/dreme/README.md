# DREME

投影 CNN 估计 B 样条运动系数。训练包含动态重建和单投影运动估计，训练后可用新角度的一个投影渲染动态体积。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1088/1361-6560/ada519)
- Python 导入使用 `from rstar_comparison.dreme import DREMEConfig, fit_dreme`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method dreme`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
