# TG-Field

These PyTorch implementations fit each case using only saved line integrals and the acquisition geometry. The fitted volumes use physical linear attenuation on the scanner fitting grid. The acquisition adapter applies the existing RSTAR crop and evaluation calibration when exporting results.

- The initializer runs CGLS and then adaptive steepest-descent POCS with nonnegative attenuation and TV. The full CUDA path uses TIGRE for projection and the iterative data updates, with a PyTorch TV step. The portable path uses a trilinear ray operator, its autograd adjoint, and SART data updates.
- The radiative Gaussian warm-up precedes a multiresolution spatial field. The dynamic configuration interpolates a joint space-time hash, applies temporal self-attention, and predicts four additive parameter offsets. A low-rank time-conditioned ResFields MLP then refines the displacement. The shared static configuration uses one spatial field for all projections.
- Refinement uses projection L1 and D-SSIM, subvolume TV and cross-view DINO-ViT features on reprojected detector crops. The frozen DINO reference path supports a cached ViT-S/16 safetensors checkpoint, a supplied local repository or the original DINO torch.hub entry.
- The paper reports 30,000 Adam updates with the first 5,000 for warm-up, decay to 10% of the six reported initial learning rates, and projection SSIM, TV, and semantic weights of 0.25, 0.05 and 0.1. The implementation exposes the unreported initializer sizes and iteration counts, hash layout, attention window, flow rank, densification policy, and crop geometry as configurable settings. It uses one view per update, unit-normalized DINO embeddings, and the RSTAR respiratory phase coordinate. [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/download/38361/42323), [author project](https://vcc.tech/research/2026/TG-Field), [DINO implementation](https://github.com/facebookresearch/dino)

- 论文实现见 [model.py](model.py)。[论文原文](https://ojs.aaai.org/index.php/AAAI/article/download/38361/42323)
- Python 导入使用 `from rstar_comparison.tg_field import TGFieldConfig, fit_tg_field`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method tg-field`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
