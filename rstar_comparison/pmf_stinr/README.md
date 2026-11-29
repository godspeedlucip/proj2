# PMF-STINR

由投影采集时间驱动的时空隐式表示及多尺度 B 样条运动。可按任意归一化采集时间渲染，也可导出 RSTAR 相位体积。

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1088/1361-6560/ad46dc)
- Python 导入使用 `from rstar_comparison.pmf_stinr import PMFSTINRConfig, fit_pmf_stinr`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method pmf-stinr`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
