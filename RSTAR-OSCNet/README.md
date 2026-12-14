# RSTAR4D + OSCNet

[模型接口](model.py) · [OSCNet 预训练](train_prior.py) · [联合训练](train_joint.py) · [成对推理](infer.py) · [核验](check.py)

## 接入方式

[RSTARWithOSC](model.py) 接收归一化输入 `[B,2,T,Z,Y,X]`。第一通道是各相位 FDK，第二通道是沿时间轴重复的同一幅静态 Prior。前端取一次 Prior，恢复为线性衰减系数 μ，逐层执行完整的 10 阶段 OSCNet。最终图像 `ListX[-1]` 恢复到主干归一化尺度后广播到所有相位，和原分相 FDK 一起进入原 [RSTAR4D Stage II](../rstar4d/models/)。

OSCNet 原任务是金属伪影去除。这里用同一幅 Prior 作为两个图像输入，掩膜全为 1，按 0.1 mm⁻¹ 对应 255 缩放，使用造影模拟数据训练。推理时先校正整幅轴位切片，再由 RSTAR 分块重建。已经校正的 Prior 请勿重复送入前端。

## 安装与来源核验

从仓库根目录执行。依赖见 [pyproject.toml](../pyproject.toml)。默认使用 CUDA，模型验证可在 CPU 运行。

```bash
python -m pip install -e .
cd RSTAR-OSCNet
python -c "from check import test_source; test_source()"
```

代码默认使用本仓库的 `rstar4d` 包。`--public` 显式选择仓库原有的公开呼吸数据 Stage II 检查点，适合做流程验证。心脏任务请使用对应的 Stage II 权重。这个分支没有附带实验影像、训练后的 OSCNet 权重、心脏模型权重或评估结果。

## OSCNet 预训练

默认从仓库根目录的 `data/train/<样本名>/` 读取训练样本，测试样本放在 `data/test/<样本名>/`。可将环境变量 `RSTAR_DATA` 指向包含 `train` 和 `test` 的其他目录。按动物划分数据集，训练与测试目录名须互斥。

每个样本需要三份同网格 float32 TIFF，轴序 ZYX，单位 mm⁻¹。预训练采样器按原实验的 256 × 288 × 288 网格设置。

| 文件 | 用途 |
| --- | --- |
| `prior_image_clean.tif` | 干净的 Prior 分量 |
| `prior_noise_grain.tif` | 与干净分量相加，构成保留颗粒噪声的图像目标 |
| `prior_noise_streak.tif` | 有符号的条纹分量 |

```bash
python train_prior.py --steps 2000 --out runs
python train_prior.py --init runs/prior_2000.pt --steps 1000 --seed 78 --out control
python check.py --osc control/prior_1000.pt
```

第二次训练的文件名只计续训步数。上述命令得到累计 3000 步的前端。`check.py` 检验源码哈希、10 相和 11 相前向、离线与在线接口一致性、冻结主干时前端接收梯度的情况。

## 端到端联合训练

每个 `--pair INPUT GT` 指向一对配准目录，可重复传入多对。使用可内存映射的未压缩 TIFF。INPUT 包含上述三个分量、其和 `prior_image.tif` 和逐相 `phase_01_reconstruction.tif` 等。GT 包含同相位的 `phase_01_gt.tif` 和 `phase_01_gt_valid_mask.tif`，掩膜非零处有效。相位从 01 连续编号，所有体数据的轴序与网格一致。

```bash
python train_joint.py --public --osc control/prior_1000.pt --pair ../data/train/example ../data/gt/example --steps 12 --out joint_run
```

将示例目录替换为自己的输入和 GT，输出目录须为空或尚未创建。默认空间块为 12 × 48 × 48，保留全部相位。训练使用 Stage II 掩膜重建损失和 OSCNet 分阶段监督，两个参数组学习率分别为 1e-5 和 1e-6。前端 BatchNorm 保持原统计量，仿射参数参与更新。`--aux-weight 0` 可单独验证重建损失的反传路径，此参数仍需配对分量文件。

训练导出 `rstar.pt`、`osc.pt` 和 `joint.json`，检查重建损失到方向共享系数的梯度、两个网络的参数更新和重载输出。短程测试只验证训练链路，真实数据的伪影改善仍需独立评估。

## HDF5 推理

输入文件含 `cbct[T,Z,Y,X]` 和 `prior[Z,Y,X]`，均为物理量 μ，单位 mm⁻¹。默认 TIFF 输出体素间距为 0.456449 mm，各轴相同。其他尺度需先核对 [cases.py](cases.py) 中的 `PITCH` 及训练尺度。

```bash
python infer.py --checkpoint joint_run/rstar.pt --osc joint_run/osc.pt --h5 ../data/case.h5 --out outputs/example
```

`case/baseline` 和 `case/osc` 使用同一组主干权重，分别以原始和校正后的 Prior 重建。`prior_x.tif` 保存校正后的 Prior。上述命令比较的是同一主干下前端的影响。若要评价联合训练相对原始 RSTAR 的增益，还需另跑联合训练前的主干作为对照。

训练和推理均支持 `--checkpoint`。带元信息的 Stage II 检查点须含 `stage=2`、`state_dict`、`model_profile` 和 `normalization`，强度域为 μ。裸 state dict 须指定 `--raw-profile official_v1` 或 `--raw-profile pig_ordered_v1`，且确认归一化为 μ / 0.02、偏移为 0。

## 研究脚本和上游来源

原实验的 RAW 读取、方向指标、消融和离线查看器依赖本地数据布局、测量几何、实验产物或额外对照。可在 [cases.py](cases.py) 中查看 `RSTAR_BASE`、`RSTAR_DATA`、`RSTAR_VIEW` 的用法。`cases.local.json` 用于原实验目录的可选配置，`train` 与 `test` 为样本名到动物编号的映射，`slabs_round1` 为目录名列表，`slabs_round4` 为相对路径，`external_scans` 将 strong 和 weak 映射到外部统计表键名。常规预训练、显式配对联合训练和 HDF5 推理均可跳过这份配置。查看器只提供 [页面模板](viewer/index.html) 和 [生成脚本](viewer.py)。

- [RSTAR4D 原论文](https://arxiv.org/abs/2403.16361) 和 [作者代码](https://github.com/ZihengD/RSTAR)。
- [Hong Wang 等的 OSCNet](https://github.com/hongwang01/OSCNet) 仅限学术用途，遵守[上游使用说明](https://github.com/hongwang01/OSCNet#license)。本分支采用 OSCNet 基础版。[Fconv.py](upstream/Fconv.py) 与初始化字典 `init_kernel.mat` 保留上游内容，[oscnet.py](upstream/oscnet.py) 仅修改字典加载路径。外层封装将共享存储的参数转成连续张量，便于优化器更新和严格重载。
