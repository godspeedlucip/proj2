# PMF-STGR

These PyTorch implementations fit each case using only saved line integrals and the acquisition geometry. The fitted volumes use physical linear attenuation on the scanner fitting grid. The acquisition adapter applies the existing RSTAR crop and evaluation calibration when exporting results.

- FDK initializes the reference anatomy. Stage 1 fits positive radiative Gaussians against directly rendered line-integral views. Stages 2 and 3 learn the motion-compensated reference anatomy, nine independent signed Gaussian basis clouds, and the six-layer projection CNN at half and full spatial resolution. The basis clouds have three spatial scales for each XYZ component.
- The CNN predicts the nine coefficients from each measured projection. The resulting backward DVF warps the voxelized reference, which is then projected. Projection L1, D-SSIM, reference subvolume TV, and basis normality follow the paper. Adaptation prunes low-amplitude Gaussians and clones or splits high-gradient Gaussians, halving the two peak amplitudes. The article does not report an augmentation schedule for this method.
- The full-fan schedule uses 5,000/1,000/1,000 updates with batches 1/32/8, a 32-voxel TV crop, the three reported 20³/22³/24³ lattice counts, and 50,000 initial reference kernels for the XCAT settings. The patient configuration raises the reference count to 100,000 and adds 1,000 Stage 2 updates for half-fan scans. The implementation exposes choices for unreported learning rates, CNN strides, covariance initialization and densification thresholds.
- The dynamic voxel projector uses TIGRE on supported CUDA acquisitions and an autograd trilinear midpoint projector on portable runs. The paper reports ODL. The shared radiative rasterizer integrates finite detector rays analytically within a support box computed from projected Gaussian covariance. This substitutes for the authors' custom CUDA rasterizer and voxelizer. [Physics in Medicine & Biology paper and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12340700/)

- 论文实现见 [model.py](model.py)。[论文原文](https://doi.org/10.1088/1361-6560/adf487)
- Python 导入使用 `from rstar_comparison.pmf_stgr import PMFSTGRConfig, fit_pmf_stgr`。
- 运行入口为 `python -m rstar_comparison.reconstruct --method pmf-stgr`，其余参数和数据格式见[运行说明](../../PROJECTION_METHODS.md)。
