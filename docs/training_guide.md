# 训练与使用说明

## 环境

本机实际验证环境：Python 3.14.3，PyTorch `2.11.0+cpu`，NumPy 2.4.4，nibabel 5.4.2，PyYAML 6.0.3，pytest 8.4.2。项目 `.venv` 通过 `--system-site-packages` 使用现有依赖，项目包以 editable 模式安装；没有修改全局依赖。

在新主机上建立独立虚拟环境，安装适合该主机的 PyTorch，再执行：

```text
python -m pip install -e ".[test]"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

远程环境安装版本必须单独验证并记录；此处不把本机 CPU 环境当成 RTX 6000 的安装配方。

## 缓存输入

JSONL 每行一个 SampleMeta，`array_path` 相对 JSONL 所在目录或使用绝对路径。字段定义见 `src/marvel/contracts.py`。训练至少包含 train、val 两个 split，动物身份不得交叉；同一份清单中禁止重复 sample_id。

训练和验证必须选择不同 split，二者均禁止选用保留的 `test` split。训练器还会独立检查两组样本的 sample_id 和 subject_id 不重叠，包括分别传入两份清单的情况。

每个 NPZ 包含以下无 batch 轴数组：

| 数组 | 形状 | 要求 |
|---|---|---|
| spar | K,Z,Y,X | 原始 PAR 数值，不逐帧减均值 |
| fdk | 1,Z,Y,X | 与 PAR 求和一致，相对误差 ≤1e-5 |
| target | 1,Z,Y,X | 训练/验证必需，纯推理可以省略 |
| coronary_mask | 1,Z,Y,X | 已膨胀的二值冠脉 ROI；完整损失模式必需 |
| valid_mask | 1,Z,Y,X | 固定二值区域；省略时全 1，不能全空 |

`source_kind` 仅接受 `synthetic_contract/simulated_ct/official_sample/real_projection`。图像张量使用 ZYX；affine 将 XYZ 体素索引映射到世界坐标。`spacing_xyz` 使用 XYZ 顺序。未知字段保持 null，不虚构 mm、HU、相位时间或标签类别。只有明确为 mm 且 affine 已知的输出才额外导出世界坐标位移 NIfTI。

合成样本的冠脉 mask 实际是测试用球形 ROI，不具备冠脉语义。真实冠脉分割需要先在训练网格按 radius=4 voxel 球膨胀；不要对已膨胀的 ROI 重复膨胀。

目前读取器将单个缓存样本读入内存，面向小体积训练缓存；不要直接把整套 141.91 GiB 猪 CT 或未裁剪的大体积当成一个样本。

## 训练与阶段切换

所有命令从项目根目录运行。基础配置是 `paper_core_stage1.yaml` 和 `paper_core_stage2.yaml`，使用六尺度 `[8,16,32,64,96,128]`、K=12、N=7、batch=1、每阶段 30 epochs。

```text
python -m marvel.train --config configs/paper_core_stage1.yaml
python -m marvel.train --config configs/paper_core_stage2.yaml --init-stage1 outputs/paper_core_stage1/best.pt
```

运行前需要准备真实缓存，并修改 `data.manifest`、`loss.intensity_scale`、设备等配置。默认正式配置的 1000 强度尺度仅适用于已确认 HU 的缓存。该路径不会自动把猪图像转换成 SPAR。

第一阶段每个体积每 epoch 抽一个 valid mask 非空的 z 切片，验证切片固定。第二阶段使用完整体积；共享权重严格加载，Z 分支和 dz 输出初始化为零，优化器重新建立。`--stage 2` 仅切换维度模式；要执行 Tetris 迁移必须同时提供 `--init-stage1`。

`--max-steps` 是包括恢复前步骤的绝对上限；达到上限时 `summary.json` 的状态为 `step_limit`，不会宣称所有 epochs 已完成。

## 断点恢复

`best.pt` 保存按验证总损失选择的权重，供推理与第二阶段初始化；`last.pt` 保存模型、Adam、调度位置、样本游标、随机状态、数据摘要以及历史最佳权重。

```text
python -m marvel.train --config configs/smoke.yaml --max-steps 2 --run-dir outputs/interrupted
python -m marvel.train --config configs/smoke.yaml --resume outputs/interrupted/last.pt --max-steps 4 --run-dir outputs/resumed
```

`--resume` 与 `--init-stage1` 互斥。恢复时允许改变输出路径、运行步数上限、设备、线程数和检查点频率，其他训练含义必须保持一致；清单和缓存内容摘要不一致时拒绝恢复。精确下一步对齐只在相同 CPU 环境验证；跨设备不承诺逐位一致。

## 日志与输出

运行目录包含 `config.json`、`environment.json`、`metrics.jsonl`、`best.pt`、`last.pt`、`summary.json`。失败时生成 `failure.json` 并退出，不自动重跑。日志记录各项损失、加权项、梯度范数、位移幅值、非正 Jacobian 比例、耗时及可用时的 GPU 显存峰值。

`mae/rmse/roi_mae` 使用原始图像数值尺度，与归一化训练损失分开记录。空或缺失 ROI 的 `roi_mae` 为 `null`；`roi_sample_count` 表示可测量 ROI 的样本数。验证指标按有测量值的样本取平均，不把缺失 ROI 算作零误差；只有全部样本明确使用 HU 时才附加 HU 字段。最佳检查点仍按验证总损失选择。

推理使用保存的实际配置，支持 target/ROI 缺失的 SPAR 缓存：

```text
python -m marvel.infer --config outputs/smoke_stage2/config.json --checkpoint outputs/smoke_stage2/best.pt --manifest data/synthetic3d/manifest.jsonl --output-dir outputs/predictions
```

每例输出数字编号 NPZ 和 JSON，保留原 sample_id。NPZ 保存 prediction、SVF 和位移；JSON 写明分量顺序、pull 方向、单位和可计算的指标。Stage1 推理逐 z 切片执行，stage2 使用三维体积。

## RTX 6000 上的验证

先核对 RTX 6000 的代际、显存和 CUDA 环境。`configs/smoke_cuda.yaml` 为待验证的 CUDA smoke 配置；它明确设置 `runtime.deterministic: false`。PyTorch 文档说明 grid_sample 的 CUDA 反向传播可能不具确定性，严格确定性配置可能直接报错。[PyTorch 2.11 grid_sample 文档](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.grid_sample.html)

```text
python -m marvel.train --config configs/smoke_cuda.yaml
python -m marvel.train --config configs/smoke_cuda.yaml --stage 2 --manifest data/synthetic3d/manifest.jsonl --init-stage1 outputs/smoke_cuda/best.pt --run-dir outputs/smoke_cuda_stage2
python -m pytest tests/test_acceptance.py -q -m gpu
```

GPU 标记测试会尝试正式 `(96,224,224)` 输入的完整前向/反向，可能受显存限制；记录 OOM 和实际配置，不能静默降低 paper_core 规模后宣称正式尺寸通过。本机 CPU 版 PyTorch 会明确跳过 GPU 测试。

## 当前验证的含义

算子、结构、训练恢复和合成拟合证明软件闭环工作。训练使用的合成纹理不是 CT 投影，拟合使用调试学习率，不能用于声称心脏运动恢复、猪数据去伪影效果或论文 Table III 复现成功。
