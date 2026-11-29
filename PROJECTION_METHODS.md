# 投影域与运动补偿方法复现

本目录在 STAM、MBST 之外实现 TG-Field、VolMoVis、PMF-STGR、PMF-STINR、DREME、Deep SAMoCo、WUTrans-MoCo 和 4D-Precise。对照以同一扫描的原始投影为起点，输出统一的 RSTAR 相位和体素网格。计划 CT 辅助方法仍使用其独立先验。各方法在评价前只读取其允许的测量数据、监督数据或先验。

## 使用本工程数据

投影方法从 RSTAR prepared manifest 中读取 `projections.h5`。需要 `mixed_line_integral`、`angles_rad`、`state_label`、`projection_index` 和完整的 `geometry_json`。保存的投影是无量纲线积分；拟合体积是 mm⁻¹。渲染连续时间的几个方法使用按采集序号归一化的时间，除非文件提供实测 `view_time_s`。VolMoVis、TG-Field 的动态形式使用已提供的相位坐标。

训练与评价的空间几何独立保存。拟合网格使用完整物体视野。裁剪过的猪数据从元数据恢复原始体尺寸、物理间距与扫描中心。输出再重采样至 RSTAR 标签网格，对声明了 `post_fdk` 的数据应用同一强度标定。几何较大的病例可显式使用 `--fit-shape Z Y X` 保持视野并降低拟合分辨率。较低分辨率是实验设置，应随结果报告。TIGRE `Siddon` 前向的训练梯度使用其 matched Backprojection，梯度是近似 adjoint。PyTorch 投影使用三线性射线积分和该积分的自动微分。

### 跑合成体模

先用 RSTAR 的 `make-phantom`、`simulate-pig` 生成带投影的 prepared 数据和动物划分。从本分支根目录运行以下命令。本地工程中对应 `comparison_method/method`。需要从独立 RSTAR4D 项目导入 `rstar4d`、匹配的 PyTorch/torchvision、CERN TIGRE 及 CUDA。4D-Precise 使用 OpenCV。TG-Field 的完整配置可传本地 DINO ViT-S/16 checkpoint，详见 [Gaussian 方法说明](GAUSSIAN_REPRODUCTION.md)。准备 Deep SAMoCo 配准监督时需要 SimpleITK，若已有配准场可直接提供。复现配置可用单独的 JSON 对象调整，并原样写入运行元数据。

```powershell
$env:PYTHONPATH = '<RSTAR4D repo>'
$manifest = '<prepared>/manifest.jsonl'
$split = '<cohort>/split.json'
$metrics = "$env:PYTHONPATH/configs/metrics/pig_attenuation_v1.yaml"

python -m rstar_comparison.projection_fixture --manifest $manifest --split $split --out runs/projection-support
foreach ($method in 'tg-field','volmovis','pmf-stgr','pmf-stinr','dreme') {
    python -m rstar_comparison.reconstruct --method $method --manifest $manifest --split $split --preset smoke --fit-shape 8 16 16 --out "runs/$method"
}
python -m rstar_comparison.reconstruct --method deep-samoco --manifest $manifest --split $split --preset smoke --fit-shape 8 16 16 --supervision runs/projection-support/samoco-supervision.jsonl --out runs/deep-samoco
python -m rstar_comparison.reconstruct --method wutrans --manifest $manifest --split $split --preset smoke --fit-shape 8 16 16 --supervision runs/projection-support/wutrans-supervision.jsonl --planning runs/projection-support/wutrans-planning.jsonl --out runs/wutrans
python -m rstar_comparison.reconstruct --method 4d-precise --manifest $manifest --split $split --preset smoke --fit-shape 8 16 16 --planning runs/projection-support/4d-precise-planning.jsonl --out runs/4d-precise
python -m rstar_comparison evaluate --manifest $manifest --split $split --predictions runs/pmf-stinr --config $metrics --out runs/pmf-stinr-metrics
```

各方法输出 `manifest.jsonl`、逐病例的 `prediction.h5` 和训练记录。投影模型和 4D-Precise 可用 `--save-case-weights` 保留模型状态，Deep SAMoCo 与 WUTrans 在训练后自动保存可复用的队列权重。体模支持文件由程序生成的计划体积和已知运动构成，流程不读取测试图像标签。短跑主要验证训练、前向、输出网格和评价兼容性。其指标不用于方法排名。

### 学习监督、计划先验与分次扫描

- **Deep SAMoCo** 的训练或验证输入由 JSONL 给出。每条含 `case_id`、`animal_id`、独立的 `acquisition_id`、`role="motion_supervision"`、`path` 和 `sha256`。HDF5 含 `volumes_mu[T,Z,Y,X]` 与 `dvf_mm_zyx[target,source,3,Z,Y,X]`，以及 `animal_id`、`spacing_zyx_mm`、`center_zyx_mm` 属性。DVF 表示目标体素至源图像采样点的 mm 位移。可用 `prepare_registered_motion` 从独立训练 CT 生成 Demons 形变场。训练可导出权重供 `--weights` 在未参与拟合的动物上复用。
- **WUTrans** 的配准训练 NPZ 含 `planning_mu_zyx`、`sparse_mu_zyx`、`reference_mu_zyx`、`planning_labels_zyx` 和 `target_labels_zyx`，与训练动物及 `role="registration_training"` 对应。数组可为 ZYX 单相位或 [T,Z,Y,X] 的相位堆栈。可从独立训练扫描对使用 NGJO 生成 `sparse_mu_zyx`。测试的 `--planning` JSONL 使用 `role="planning"` 及同一套身份、路径和哈希字段。对应 NPZ 含同一动物的独立计划 CT `volume_mu_zyx`、`voxel_spacing_zyx_mm`、`center_zyx_mm`。
- **4D-Precise** 也读 `--planning`。NPZ 含 `reference_mu_zyx`、`mean_dvf_mm_xyz[phase,Z,Y,X,3]`、`phase_labels`、`source_id`、`voxel_spacing_zyx_mm`、`center_zyx_mm` 和可选 `bone_mask_zyx`。可由 `PrecisePrior.from_planning_cts` 调用 NiftyReg 从独立计划 4DCT 得到先验。若有早期独立治疗分次，用 `--fitting-fractions` 提供 JSONL，每条为 `{"case_id":"target","manifest":"earlier.jsonl","fit_case_ids":["earlier1"]}`。这些分次用于拟合，输出病例仅提供推理投影。没有早期分次时，运行入口明确记录为当前扫描的离线投影拟合。真实数据使用默认 Amsterdam Shroud 提相，合成验证可显式使用仿真相位标签。

哈希可阻止同一文件充当独立先验，并在提供 `source_sha256s` 时检查原始扫描哈希重叠。采集独立性和分次顺序由可信的原始记录确认，另存测试真值仍会泄漏。计划或注册数据必须来自实际独立采集，或用于验证的独立程序体模。连续时间方法将各相位的测量时刻用于导出统一的 RSTAR 相位。

## 逐篇实现与原文差异

| 方法 | 复现内容与验证边界 |
| --- | --- |
| TG-Field | CGLS 与 ASD-POCS 初始化、放射高斯、几何特征与时空注意力、残差运动流、L1/D-SSIM/TV 与冻结 DINO 语义损失。短跑和 DINO 单独跑通，原文 30,000 步训练与速度未验证。[论文](https://ojs.aaai.org/index.php/AAAI/article/download/38361/42323) |
| VolMoVis | 三平面参考体、HexPlane 连续相位形变、均匀投影块射线抽样、静态/形变/联合三阶段以及形变传播标签。体积与标签可交给可视化工具。GPU 前端、帧率和原文渲染器未核验。[论文](https://ieeexplore.ieee.org/document/11261850/) |
| PMF-STGR | FDK 参考高斯、九个有符号 Gaussian MBC 和投影 CNN，三阶段数据一致性与高斯密度调整，可输出逐视图 DVF。论文级点数、迭代数、真实数据精度及耗时未验证。[论文](https://doi.org/10.1088/1361-6560/adf487) |
| PMF-STINR | 多尺度空间/时间哈希编码、三层三分量 B 样条运动场、分阶段投影训练。相位图像采用同相位测量时刻的运动系数聚合。低预算模型可见少量负衰减下冲。[论文](https://doi.org/10.1088/1361-6560/ad46dc) |
| DREME | 参考 INR、低秩 B 样条运动、投影编码器、重建与实时估计双任务。训练包含去相关正则、反向一致性、投影角度与运动的模拟增广。扫描范围的零均值约束在小批上近似，逐视图推理单独验证。[论文](https://doi.org/10.1088/1361-6560/ada519) |
| Deep SAMoCo | 用单角度归一化更新形成 U-Net 输入，将 mm DVF 作用于各单角度加权 FDK 再累加，最后施加单独训练的 RAC。TIGRE 的单角度 FDK 按扫描长度归一化。论文允许替代配准，本实现提供 Demons，可读取外部 VoxelMorph 等生成的监督。训练的全视角模糊参考从同一监督 CT 序列模拟，推理参考来自当前实测扫描。每相位选取最接近扫描中点的真实视图进行对照，亦支持任意已采集单视图输出。[论文](https://doi.org/10.1002/mp.17911) |
| 4D-Precise | CLAHE、Amsterdam Shroud/Hilbert、相位高斯计划先验、U-Net/LSTM 的逐视图后验、KL、骨区及平滑损失。DRR 为共用的单能 PyTorch 射线积分，缺少原文的材料感知模拟。NiftyReg 调用和字段方向通过软件替身验证，原生 NiftyReg 及独立治疗分次未验证。[论文](https://doi.org/10.1016/j.cmpb.2024.108158) |
| WUTrans | NGJO 稀疏投影重建、频域分支配准、单向查询跨模态注意力和 SEFF 融合。本文档后续记录了在猪数据上引入独立 pCT 和解剖标签的要求。原文的真实 CT 训练集和完整训练尚未验证。由队列高质量标签训练 SEFF，原文未说明该部分的监督细节。[论文](https://doi.org/10.1016/j.bspc.2024.107197) |

各论文未公开的架构维度、现实数据处理细节和训练设置均是根据论文的独立实现选择。完整预算和临床数据统计尚未执行。


## 已验证

八种方法均在 16 GB RTX 4070 Ti SUPER 上通过了统一运行入口的短跑。每种使用同一个留出体模的 200 张原始投影，输出 `[10,16,32,32]` 的体积，并由 RSTAR 读取独立目标计算 MAE、RMSE 和 SSIM。Deep SAMoCo 的运动与 RAC 训练使用训练及验证动物的独立合成监督。WUTrans 和 4D-Precise 使用与测试目标分开的合成计划 CT。几何适配额外在一个已有猪病例检查了完整扫描拟合网格到 RSTAR 裁剪网格的转换。

