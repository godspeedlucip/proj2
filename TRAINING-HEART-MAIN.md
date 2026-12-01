# RSTAR–MARVEL heart_main gt_direct 训练方案

## 模型与任务

- 上游分支 `rstar-marver`：`114553c828b39c302907fde803c1f8a6f72fee9b`（内置 independent Stage II MP-Net）。本地为经树/对象哈希验证的浅检出，额外改动仅用于 heart_main 真实数据接入、训练协议和测试。
- 冻结现成 Stage II RSTAR+STAM+PIDA（`/data2/liuyang/proj_2/rstar-stam-pida/train/checkpoints/best.pt`）；其完整训练已结束，且与 RSTAR4D 原扫描划分和本次 direct 配对一致。父权重 SHA-256：`a91e3e37e525f10bba9a1f5a745b87aa6f54b86c9caf60baca9cca4f46b6b212`。
- 训练 MP-Net 全部 1,763,900 个参数（从头初始化）。使用分支内置的独立复现模型，不宣称与作者权重数值等价。
- 输入原始单相位稀疏 FDK，加上所有相位投影产生的运动模糊 prior。MARVEL 使用真实投影序列的 12 个有序子窗、原始几何、固定 FDK 权重；先补偿部分全扫描贡献，再施加原后 FDK 标定。冻结 RSTAR 完成最终重建。GT 为源 CT 直接重采样的 gt_direct，有效域用对应 mask。

## 数据与抽样

沿用 `/data2/liuyang/proj_2/rstar/data/heart_main_v1/scan_split.json`。训练 44 扫描 448 相位、验证 6 扫描 61 相位、测试 13 扫描 131 相位。扫描划分并非生物个体独立划分；保持原 `biological_animal_id`，不宣称未见动物评估。10/11 实际相位全部保留。

所有数据链接和输出存储在 `/data2/liuyang/proj_2/rstar-marvel`。重新核验 63 个扫描的 TIFF/配对 HDF5、当前重建配置、GT 配置、投影几何、投影标签、12 窗口、原始 FDK 回放。原始配对及已有 600 视图投影采用同文件系统硬链接、不复制。为适应剩余空间和显存，按需缓存每扫描 4 个固定种子随机原分辨率 16×64×64 空间裁块的完整相位和 MARVEL 贡献，不缓存全分辨率 12×T 巨型体积；每轮在当轮扫描中随机无放回抽 2 个不同裁块。原始扫描仍全覆盖，测试数据不进入优化。每轮独立抽取 ceil(0.1×44)=5 个训练扫描、ceil(0.1×6)=1 个验证扫描。记录所有扫描/裁块 IDs 和坐标。由于模拟采集仅有等间隔视图，没有测量时钟，选窗使用明确记录的名义均匀视图时钟，不声称是真实秒数。

## 训练与收敛

- 先完成真实投影重新生成与加和数值检查，再对训练/验证各一个 T10、T11 扫描短训两轮，检查优化器更新、父网络冻结、损失、显存和 checkpoint 读取。仅通过后正式启动。
- Adam，初始 `1e-4`；nnU-Net PolyLR `lr = 1e-4 × (1 - (epoch-1)/1000)^0.9`。warmup 10 轮仅 prior 和 SVF 正则；之后联合训练，prior MAE 除以 0.02 平衡强度量纲、RSTAR 归一化有效域 L1+0.1×SSIM、SVF 平滑权重 0.001。所有参数与实际数据配置见 `configs/heart_main_gt_direct.json`。
- 联合阶段至少 120 轮，再比较三段连续 30 轮平均的 train/validation loss；均相对波动不超过 2% 作为当前实验收敛判据。1000 为 PolyLR 规划上限而非收敛证明，若到达上限不满足，状态标为未收敛，后续根据曲线继续调整。
- 每轮原子保存完整 MP-Net、Adam、RNG、超参数、冻结父权重哈希及数据划分的 `train/checkpoints/epoch_NNNN.pt`；`last.pt`、`best.pt` 通过硬链接节约空间。
- 监控每半小时报告实际运行 epoch、训练/验证 loss、学习率、GPU 显存、逐轮 ckpt 及趋势。长训入口 `scripts/launch_heart.sh` 带独占锁、PID 和日志，续训使用对应 `last.pt`。

## 数据与运行入口

所有 GPU 命令在具备本机 GPU 设备权限的环境执行，启动前重查 `nvidia-smi` 并选择可用物理卡，以 `CUDA_VISIBLE_DEVICES` 限定。`PYTHONPATH` 包含此分支及原版要求的 `/data1/liuyang/proj_2/advance/rstar-pida`（父依赖提交 `2944ade`）。Python 使用 `/data2/liuyang/proj_2/rstar/venv/bin/python`。

- `scripts/stage_heart_main.py`：GT/稀疏重建/prior 配对及窗口核验。
- `scripts/stage_projections.py`：原始投影核验和硬链接。
- `scripts/preflight_projection.py`：重新生成一份真实投影及物理 FDK/贡献分解预检。
- `scripts/smoke_heart.py`：T10/T11 真实数据短训。
- `scripts/launch_heart.sh <物理GPU>`：正式启动或经 checkpoint 续训。

## 运行记录（2026-11-30）

- 16:43 正式启动于物理 GPU 3，PID 2457025，初始训练阶段以实际生成 PAR 为主。
- 19:52 Epoch 6 完成，`epoch_0006.pt` 与 `last.pt` 同 inode，完整权重、Adam 及 RNG 可读；已完成 checkpoint 1–6。为解决共享 HDD 重复 I/O，缓存读取切换为等值的进程内 NumPy 数组复用（全部 50 个训练/验证扫描的四个裁块上限约 14 GiB，持久缓存仍在 data2）。44 项测试通过。核验目标 PID 后正常终止旧进程，并从相同 `last.pt` 在低负载物理 GPU 5 续训。新 PID 2735199，Epoch 7 的扫描抽样及 LR 与原尝试完全一致。

## 每 10 epoch 全测试集指标（用户补充要求）

- 从 `epoch_0010.pt` 开始，对每个 10 的倍数 checkpoint 独立评估精确原测试划分（13 扫描、131 相位），与训练/验证抽样和收敛判断隔离。
- 每个测试扫描按原分辨率流式生成真实 12-window 短扫描 PAR 与全扫描贡献；MP-Net 对整幅图像的重叠 3D tile 估计运动并融合动态 prior，冻结 RSTAR 跨全部相位滑窗输出重建。GT 仍为原 `gt_direct`，所有有效体素参与误差统计；运动场边界不支持区域使用原 static prior，而不是从指标中排除。
- SSIM 使用既有 RSTAR4D 固定物理窗 [0, 0.05]、11×11 高斯窗口、完整有效域中心。MSE/RMSE/MAE 使用未裁剪的原强度，PSNR 的峰值范围为 0.05。每扫描相位按有效体素或 SSIM 中心聚合；最终扫描等权平均及 SD。
- 结果输出 `test_metrics/epoch_NNNN/metrics.json`、逐扫描含逐相位指标 `scans/*.json`，并维护 `test_metrics/summary.csv`。以完整 checkpoint SHA、父权重 SHA、实际扫描文件身份与评估配置保证可追溯。不会保存庞大全体积预测或测试 PAR 重复文件；需要时按期重建和评分。
- GPU 验证已使用原验证集 T10 裁块和 Epoch 8 权重通过（不计入测试结果）。2026-11-30 20:49 独立测试进程启动于物理 GPU 0，PID 2812922，等待 Epoch 10 出现，训练继续运行于 GPU 5。完整测试需时较长，若后续训练提前到达下一次 checkpoint，按序评估，确保每个对应的 checkpoint 均有对应测试结果。

- 2026-11-30 22:57 用户更新指令：“不再评估，直接训练”。已核对并单独停止测试评估进程 PID 2926334（SIGTERM，完成的逐扫描指标文件保留，未完成的测试结果不视为全测试集报告），训练 PID 2735199 完全不变。不再启动测试评估，继续原训练、PolyLR 及逐轮 checkpoint 直至收敛。

## 最终结果

2026-11-30 23:06，正式训练在 Epoch 388 按原设收敛规则自动正常结束，未达到 1000 轮上限。最近三个 30-epoch 均值窗口（299–328、329–358、359–388）：train 0.217491 / 0.219736 / 0.216128，相对范围 1.656%；validation 0.163285 / 0.162054 / 0.161637，相对范围 1.015%；两者均低于 2%。最终学习率 6.437458e-5。单轮 loss 受随机样本难度波动影响，不单独用来判断收敛。

最终独立审计 `/data2/liuyang/proj_2/rstar-marvel/train/convergence_audit.json` 通过：全部 63 个扫描和原划分、50 个 PAR 缓存银行/200 裁块/2036 相位裁块/6908 个缓存数组、388 轮随机抽样及 PolyLR、全部 388 个可读取 checkpoint（约 7.71 GiB），共 3880 次优化器更新。49 项代码测试通过。`last.pt` 对应第 388 轮收敛模型，`best.pt` 对应随机验证最低 loss 的第 179 轮；后者不是完整测试集最优证明。训练和测试进程均已退出；用户取消全测试评估，因此不宣称完整测试集 SSIM/PSNR/MSE/RMSE 结果。
