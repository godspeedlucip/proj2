# RSTAR4D 图像域对比方法

八种投影、运动补偿与计划 CT 方法的复现见 [投影方法运行说明](PROJECTION_METHODS.md)。

**直接对比方法为 STAM 和 MBST。** 两者与 RSTAR4D 一样，从稀疏相位投影的 FDK 图像出发，输出相位分辨的 CBCT。STAM 同时读取所有相位的同一轴位层及同次扫描的 RSTAR 先验图像。MBST 逐相位、逐层恢复，输入只包含该相位的 FDK 图像。三者可以共享采集仿真、病例划分、输出空间、有效掩膜和评价脚本。[RSTAR4D](https://arxiv.org/abs/2403.16361) · [STAM](https://doi.org/10.1016/j.bspc.2025.108480) · [MBST](https://doi.org/10.1016/j.cmpb.2025.108637)

## 论文实现目录

本分支根目录对应本地 `comparison_method/method` 目录的内容。另备 RSTAR4D 代码并将其仓库根目录设置为 `PYTHONPATH`。共用读取、评价和运行入口放在 `rstar_comparison/`，共享的高斯投影与样条运动算子放在 `rstar_comparison/shared/`。[RSTAR4D 源码](https://github.com/godspeedlucip/proj2/tree/rstar)

| 论文方法 | 实现目录 |
| --- | --- |
| STAM | [`stam/`](rstar_comparison/stam/README.md) |
| MBST | [`mbst/`](rstar_comparison/mbst/README.md) |
| TG-Field | [`tg_field/`](rstar_comparison/tg_field/README.md) |
| PMF-STGR | [`pmf_stgr/`](rstar_comparison/pmf_stgr/README.md) |
| PMF-STINR | [`pmf_stinr/`](rstar_comparison/pmf_stinr/README.md) |
| DREME | [`dreme/`](rstar_comparison/dreme/README.md) |
| VolMoVis | [`volmovis/`](rstar_comparison/volmovis/README.md) |
| Deep SAMoCo | [`deep_samoco/`](rstar_comparison/deep_samoco/README.md) |
| WUTrans-MoCo | [`wutrans/`](rstar_comparison/wutrans/README.md) |
| 4D-Precise | [`precise4d/`](rstar_comparison/precise4d/README.md) |

## 十种方法的适用性

| 方法 | 结论 | 论文输入和输出所决定的比较条件 |
| --- | --- | --- |
| STAM | 直接对比，已实现 | 同一轴位的全相位 gated FDK 和 3D CBCT 先验切片 → 对应各相位的恢复切片。可复用 RSTAR 的同次扫描先验与配对标签。[§2.1，图 1–2](https://doi.org/10.1016/j.bspc.2025.108480) |
| MBST | 直接对比，已实现 | 单相位稀疏 FDK 切片 → 恢复切片。训练采用掩码 Swin Transformer。各相位按相同规则处理并重新堆叠。[§2.2，图 2](https://doi.org/10.1016/j.cmpb.2025.108637) |
| TG-Field | 可做端到端补充对比 | 从原始稀疏投影优化高斯衰减场及动态形变。可用同次扫描的投影与几何，并在相同相位和体素网格上评价。比较范围包括重建全过程。[动态方法与实验](https://ojs.aaai.org/index.php/AAAI/article/download/38361/42323) |
| VolMoVis | 可做端到端补充对比 | 用投影及角度、连续呼吸相位建模参考体积和连续形变。在相同相位采样后可比较重建精度。实时体生成与可视化另行评价。[§3.1–3.4](https://ieeexplore.ieee.org/document/11261850/) |
| WUTrans | 当前协议缺少必要先验 | 完整 WUTrans-MoCo 包含投影域 NGJO-Net、以独立高质量计划 CT 为源的跨域配准，以及融合。需同动物独立 pCT 和相应解剖监督。以测试目标或其相位替代计划 CT 会泄漏信息。[§2，图 1](https://doi.org/10.1016/j.bspc.2024.107197) |
| PMF-STGR | 可做端到端补充对比 | 从按时刻组织的原始投影联合拟合 3D 高斯和连续运动，无需外部预先建好的运动模型。对比时需固定投影几何、时间到相位的映射及逐病例优化预算。[§2.1–2.3](https://doi.org/10.1088/1361-6560/adf487) |
| PMF-STINR | 可做端到端补充对比 | 用原始投影拟合空间和时间隐式表示及 B 样条运动。需按同一扫描协议重建和对齐相位，保持测试真值隔离。[§2.1–2.2](https://doi.org/10.1088/1361-6560/ad46dc) |
| DREME | 可做端到端补充对比 | 从当前 CBCT 投影联合优化动态重建和投影编码器。可评价重建子任务的相位输出。单投影实时估运动需要单独的时序协议。[§2.1–2.3](https://doi.org/10.1088/1361-6560/ada519) |
| Deep SAMoCo | 可做运动补偿专项对比 | 从单角度重建及初始 3D 图估计 DVF，再做运动补偿重建和残余伪影校正。需原始投影序列及独立的运动监督生成流程，原文输出对应单视图采集时刻。[§2.1–2.2](https://doi.org/10.1002/mp.17911) |
| 4D-Precise | 当前协议缺少必要先验 | 由治疗期 kV 投影、参考 CT 和计划 4DCT 运动分布估计连续 DVF。独立计划扫描、配准和统一时相采样具备时可做有先验的专项比较。[§2.1–2.3](https://doi.org/10.1016/j.cmpb.2024.108158) |

比较实验应先固定原始扫描、视角数与几何、gated FDK 脚本、重建网格、强度和动物级划分。主表使用统一的整卷测试输出和 RSTAR 掩膜评价。原文 STAM 的先验由全投影直接 FDK 得到。RSTAR 的数据生成可选择 `all_views_fdk` 或按相位投影数加权 FDK，比较前应固定并记录这一设置。不同方法保留其原文输入与损失。MBST 可在多个采样条件混合训练，需要在准备 manifest 时明确是固定条件还是混合条件。外部预训练（STAM 的 SAM ViT-B）与每种方法的训练预算应随结果报告。

## 复现范围

- **STAM** 实现四组、每组 3 个 Joint Block，空间和时间分支共享 SAM 注意力及其归一化。加载 SAM ViT-B 并冻结其原始参数，训练残差 Adapter、先验编码器与多尺度解码器。未公开的配置采用 128 维 Adapter、32 / 64 / 128 / 256 通道的先验编码器、SAM 的 16 像素 patch 与空间窗口，以及沿相位轴插值的相对位置表。输出头按相位共享权重，可使用 10 或 11 相位。使用 MAE + RMSE + 100 × (1 − SSIM)。由 RSTAR metadata 逆变换到 HU，或由标明 `mu_water` 的衰减系数换算到等效 HU。SSIM 使用原文的 3,000 HU 动态范围和 11 × 11 窗口。默认 Adam 学习率 1e−4、β=(0.9, 0.999)、批大小 1、50 个等效 epoch，每 10 个减半学习率。无完整 11 × 11 有效窗口的训练块只有像素损失。
- **MBST** 实现 60 / 120 / 240 / 480 通道的四级残差 Swin 主干，每级 6 个 STL，6 个头和 8 × 8 窗口。训练在每层替换 25% 的空间 token，推理关闭替换。以 64 × 64 裁块优化 L1，默认 Adam 学习率 1e−4、β=(0.9, 0.99)、批大小 16、120,000 步。图 2 未展开的阶段过渡采用 Swin V1 patch merging，交替使用 0 和半窗移位，解码采用三级 2× 像素重排。
- **猪心数据适配** 按 RSTAR 的 HDF5、动物划分和强度 metadata 读取数据，训练对无效体素使用掩膜。STAM 一次处理全 T，MBST 每样本选择一个相位。推理逐轴位层，采用重叠块与 Gaussian 权重融合。输出保持原坐标、相位顺序、强度域及源文件 SHA-256。评价复用已有 RSTAR 评价器，默认校验输出覆盖完整的 test 划分，并保存对应病例与动物清单。

这两套代码根据论文重建网络。公开资料没有给出作者训练权重、完整数据划分和全部工程细节。该实现用于在 RSTAR 数据上重新训练和跑对照。几步体模验证只检查代码闭环。

## 运行

在本文档所在目录运行。依赖独立的 RSTAR4D 项目的 `rstar4d` 包及其训练依赖，另外需要与 PyTorch 匹配的 torchvision。已验证 Python 3.9.23、PyTorch 2.3.1+cu118 和 torchvision 0.18.1+cu118。STAM 初始化使用官方 [SAM ViT-B 权重](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)，提供本地文件路径。

```powershell
$env:PYTHONPATH = '<RSTAR4D repository root>'
$manifest = '<prepared data>/manifest.jsonl'
$split = '<animal split>/split.json'
$sam = '<weights>/sam_vit_b_01ec64.pth'
$metrics = "$env:PYTHONPATH/configs/metrics/pig_attenuation_v1.yaml"

python -m rstar_comparison train --method mbst --manifest $manifest --split $split --run-dir runs/mbst --amp
python -m rstar_comparison train --method stam --manifest $manifest --split $split --run-dir runs/stam --sam-checkpoint $sam --amp

foreach ($method in 'mbst','stam') {
    python -m rstar_comparison predict --manifest $manifest --split $split --checkpoint "runs/$method/best.pt" --out "runs/$method/predictions" --amp
    python -m rstar_comparison evaluate --manifest $manifest --split $split --predictions "runs/$method/predictions" --config $metrics --out "runs/$method/evaluation"
}
```

STAM 以训练病例的轴位层数之和定义每个等效 epoch 的抽样次数，每步在一个训练动物上随机取一个包含全部相位的裁块。两种方法均可用 `--steps` 覆盖训练预算。请为训练、预测和评价选择尚未创建的输出目录。内存受限时可给 MBST 指定较小的 `--batch-size`，或给 STAM 指定较小的 `--tile` 并记录。训练中断后用原参数和同一目录加 `--resume`，STAM 续训时省去 `--sam-checkpoint`。在无兼容 CUDA 的环境使用 `--device cpu` 并省去 `--amp`。

```powershell
$env:STAM_SAM_CHECKPOINT = $sam
python -m unittest discover -s tests -v
```

## 已验证

- 21 项测试通过，覆盖真实 SAM 权重加载、SAM 冻结与梯度、10/11 相位、MBST 掩码、HU 换算、续训检查点恢复和病例划分。
- 在 16 GB RTX 4070 Ti SUPER 上使用 RSTAR 已准备的三个合成动物做 GPU 短跑。两种方法使用默认裁块与批大小完成训练及续训，导出 `[10,16,32,32]` 的独立测试体积，并由 RSTAR 计算 MAE、RMSE 和 SSIM。

