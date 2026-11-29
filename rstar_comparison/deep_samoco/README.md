# Deep SAMoCo

从单视角 SART 更新估计形变，对单角度加权 FDK 做运动补偿，并使用单独训练的残余伪影校正网络。训练需独立监督 CT 和 DVF，或使用已有权重。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1002/mp.17911)
- Python 导入使用 `from rstar_comparison.deep_samoco import SAMoCoConfig, fit_deep_samoco`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method deep-samoco`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
