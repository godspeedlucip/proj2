# VolMoVis

由同一扫描投影拟合三平面参考体积和 HexPlane 相位形变。可在统一相位输出体积，并用同一形变传播参考分割。

- 论文实现见 [model.py](model.py)。[论文原文](https://ieeexplore.ieee.org/document/11261850/)
- Python 导入使用 `from rstar_comparison.volmovis import VolMoVisConfig, fit_volmovis`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method volmovis`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
