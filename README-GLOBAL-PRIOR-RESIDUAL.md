# RSTAR + STAM：PIDA 启发的全局先验残差改进

本分支基于 `restar-pida`，保留原 RSTAR4D、STAM、PIDA 结构及其训练接口，包含原始 PIDA 的多尺度特征融合、对齐和残差候选实现。最终记录的高 PSNR 方案是经过微调的 RSTAR+STAM 主干，接一个单独学习的全扫描先验残差融合模块，而不是把增益归因为原始 PIDA 的 DA 分支。不给出新增校正权重参数时，原推理行为不变。

## 结构与训练

- 主干仍输出多相位重建。固定主干后，全局校正模块仅输入重建结果、稀疏相位 FDK 和同次扫描的静态参考；不把 GT 或有效区掩膜作为校正网络输入。
- 轴向分支提取 42 维全扫描可观测特征，空间分支在 4×16×16（ZYX）粗网格提取 34 维特征；独立编码重建/FDK/先验，多尺度卷积、轴向上下文、可靠性门控和粗细层级残差用于预测跨相位共有偏差。
- 输出 `Y_t = H_t + 0.02 * D`。校正字段广播至所有相位；最终模型将六个轻量残差模型等权融合，仅执行一次主干重建。
- 训练使用原始 44 个训练扫描的五折生物组交叉验证选择候选，再用全部训练扫描重新拟合。Adam、PolynomialLR power=0.9、扫描级对数 MSE、空间平滑和残差幅度约束。主干微调采用多项式学习率、冻结预热后联合训练；学习率和训练轮数并非与 nnU-Net 全部相同。

## 实验结果

原始完整测试集为 13 个扫描、131 个相位，保持原物理评价量程 0.05 mm⁻¹、有效掩膜、输出窗口 (16,128,128)、重叠 (8,64,64)、扫描等权平均。

| 方法 | PSNR (dB) | SSIM | MSE |
| --- | ---: | ---: | ---: |
| 历史 RSTAR+STAM | 29.354009 | 0.944017 | 3.093930e-6 |
| 微调后冻结主干 | 29.990415 | — | 2.676310e-6 |
| 初版全局校正（第一次完整测试） | 31.825092 | 0.945478 | 1.727405e-6 |
| 最终六残差模型融合（第二轮完整复测） | **32.428593** | **0.946550** | **1.492431e-6** |

最终相对历史基准 +3.074584 dB，相对同一次固定主干 +2.438177 dB；13 个扫描均改善。完整验证集 6 扫描、61 相位：固定主干 30.312264 dB，固定主干加局部 PIDA 30.287474 dB，最终全局融合 32.655751 dB。局部 PIDA 与全局模块是不同候选，最终结果没有包含原始局部 PIDA 分支。

第一轮测试已被观察，因此最终数字是已知历史测试集上的第二轮复测，不是新的独立盲测。候选结构和融合根据训练组交叉验证与验证集选择；没有使用测试 GT 或测试特征拟合模型。

## 源码入口

- `validation/coarse_calibration.py`：空间特征编码与残差训练。
- `validation/hybrid_calibration.py`：轴向/空间混合与融合推理。
- `validation/cross_scale_calibration.py`：跨尺度轴向上下文和空间金字塔。
- `validation/hierarchical_calibration.py`：粗细层级残差。
- `validation/select_full_calibration.py`、`validation/select_cross_scale.py`：训练组交叉验证及融合选择，支持原实验环境中的训练 profile 和输出路径。
- `validation/calibrated_prediction.py`、`rstar4d/inference/global_prior.py`：冻结全局校正推理。
- `validation/evaluate_calibrated.py`、`validation/evaluate_final_test.py`、`validation/partitioned_metrics.py`：完整物理图像验证、可追踪复测与配对主干消融。

## 推理

本分支提供源码、训练配置、测试和汇总实验说明，不上传原始扫描、GT、训练日志、私有检查点或逐病例评价文件。需要使用本地保存的配套权重及数据。最终权重 SHA256：

- RSTAR+STAM 主干 `v2_host.pt`: `d4170da22c99f6168d1b86bf52adfee8bf989323c2c52b153a1c3b169c9f3100`
- 六模型校正 `calibration.pt`: `8ebcb2f0ca001ed631a6348c7f009c0dcdeda631a6ba7ce095f97fb72497634d`

参照 `README-training.md` 安装依赖，在本仓根目录运行。先设置 `HOST_CHECKPOINT`、`CALIBRATION_CHECKPOINT`、`DATA_ROOT`（包含 `manifest.jsonl` 和 `scan_split.json`）和 `GPU_ID`（通过 `nvidia-smi` 确认可用物理 GPU）：

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" python -m rstar4d infer \
  --checkpoint "$HOST_CHECKPOINT" \
  --global-calibration "$CALIBRATION_CHECKPOINT" \
  --manifest "$DATA_ROOT/manifest.jsonl" --split "$DATA_ROOT/scan_split.json" \
  --split-name val --mode tiled --tile 16 128 128 --overlap 8 64 64 \
  --device cuda --export h5 --out runs/inference_hierarchy6_val
```

该校正产物与主干 SHA256、训练时的物理归一化和分块配置绑定，推理导出时会记录校正权重身份。训练组交叉验证/评价脚本中的实验数据和基准路径需要与实际环境匹配；推理 CLI 可以直接指定任意合法数据清单。

回归测试：`python -B -m unittest discover -s tests -q`。原实验完整代码回归 147 项（138 通过、9 跳过）。
