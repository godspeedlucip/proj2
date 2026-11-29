# MBST

逐轴位、逐相位处理相位 FDK。网络为四级掩码 Swin 主干，训练时替换空间 token，推理时关闭掩码。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1016/j.cmpb.2025.108637)
- Python 导入使用 `from rstar_comparison.mbst import MBST`。
- 运行入口为 `python -m rstar_comparison train --method mbst`，其余参数和数据格式见[运行说明](../../README.md)。
