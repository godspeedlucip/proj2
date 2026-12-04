# MARVEL 网络结构与训练流程复现

本项目实现论文核心计算链：**MP-Net → SVF 积分 → PAR warp-sum → 图像与运动平滑损失 → 两阶段训练**。它是依据论文 的独立实现，尚未验证与作者权重兼容。

第一阶段交付支持合成样本训练、阶段迁移、精确 CPU 断点恢复、无标签推理及猪 CT 数据只读检查。普通 CT NIfTI 不是 SPAR；当前猪数据清单不能直接用于 MARVEL 训练。

## 快速运行

在项目根目录打开 PowerShell，创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
$marvelPython = '.\.venv\Scripts\python.exe'
& $marvelPython -m pip install -e ".[test]"
& $marvelPython -m marvel.make_synthetic --config configs/smoke.yaml
& $marvelPython -m marvel.train --config configs/smoke.yaml
& $marvelPython -m marvel.make_synthetic --config configs/smoke.yaml --motion 3d --output-dir data/synthetic3d
& $marvelPython -m marvel.train --config configs/smoke.yaml --stage 2 --manifest data/synthetic3d/manifest.jsonl --init-stage1 outputs/smoke_stage1/best.pt --run-dir outputs/smoke_stage2
& $marvelPython -m marvel.infer --config outputs/smoke_stage2/config.json --checkpoint outputs/smoke_stage2/best.pt --manifest data/synthetic3d/manifest.jsonl --output-dir outputs/smoke_predictions
```

生成器和新的训练运行拒绝覆盖非空目录。再次运行时使用新输出路径。上面的 2 epochs 是流程演示，不是论文的完整 30+30 epochs。

## 验证

```powershell
& $marvelPython -m pytest tests -q -m 'not gpu and not slow'
& $marvelPython -m pytest tests/test_acceptance.py -q -s -m slow
```

慢速验收使用独立 `configs/overfit.yaml`，保持固定样本、种子与有效区域，在每阶段最多 300 步内要求 L1 下降至少 50%。其学习率 `1e-2→1e-3` 仅用于软件拟合检查。论文配置继续使用 `1e-4→1e-5`；不能把调试拟合视为论文实验结果。

## 文件入口

- `src/marvel/models/`：MSTC、跨维连接、3D 解码器、MP-Net。
- `src/marvel/motion/`、`reconstruction/`：pull warp、位移空间变换、积分与重建。
- `src/marvel/training/`：Tetris、Adam、日志、检查点与恢复。
- `docs/training_guide.md`：安装、数据格式、训练、恢复、推理和 GPU 使用。
- `docs/reproduction_notes.md`：论文差异、验收边界和实现决定。

## 数据检查

```powershell
& $marvelPython -m marvel.inspect_data --root 'C:/path/to/pig-data' --output-dir outputs/pig_inventory
```


现有验证使用 CPU 环境。完整 SPAR 生成、PAD 2.0、目标 GPU 和临床实验尚未验证。
