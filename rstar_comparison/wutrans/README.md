# WUTrans-MoCo

NGJO-Net 拟合稀疏投影，WUTrans 估计计划 CT 到目标相位的形变，SEFF 融合图像。入口要求独立计划 CT 和训练队列或已训练权重。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1016/j.bspc.2024.107197)
- Python 导入使用 `from rstar_comparison.wutrans import WUTransConfig, fit_wutrans`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method wutrans`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
