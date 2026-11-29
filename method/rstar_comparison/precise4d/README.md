# 4D-Precise

从 kV 投影序列估计逐视图 Gaussian DVF 后验，用空间变换网络变形计划 CT 并计算 DRR。需要独立的参考 CT 和计划 4DCT 形变先验。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1016/j.cmpb.2024.108158)
- Python 导入使用 `from rstar_comparison.precise4d import Precise4DConfig, fit_precise4d`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method 4d-precise`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
