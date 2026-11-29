# TG-Field and PMF-STGR on RSTAR projection data

These PyTorch implementations fit each case using only saved line integrals and the acquisition geometry. The fitted volumes use physical linear attenuation on the scanner fitting grid. The acquisition adapter applies the existing RSTAR crop and evaluation calibration when exporting results.

## TG-Field

- The initializer runs CGLS and then adaptive steepest-descent POCS with nonnegative attenuation and TV. The full CUDA path uses TIGRE for projection and the iterative data updates, with a PyTorch TV step. The portable path uses a trilinear ray operator, its autograd adjoint, and SART data updates.
- The radiative Gaussian warm-up precedes a multiresolution spatial field. The dynamic configuration interpolates a joint space-time hash, applies temporal self-attention, and predicts four additive parameter offsets. A low-rank time-conditioned ResFields MLP then refines the displacement. The shared static configuration uses one spatial field for all projections.
- Refinement uses projection L1 and D-SSIM, subvolume TV and cross-view DINO-ViT features on reprojected detector crops. The frozen DINO reference path supports a cached ViT-S/16 safetensors checkpoint, a supplied local repository or the original DINO torch.hub entry.
- The paper reports 30,000 Adam updates with the first 5,000 for warm-up, decay to 10% of the six reported initial learning rates, and projection SSIM, TV, and semantic weights of 0.25, 0.05 and 0.1. The implementation exposes the unreported initializer sizes and iteration counts, hash layout, attention window, flow rank, densification policy, and crop geometry as configurable settings. It uses one view per update, unit-normalized DINO embeddings, and the RSTAR respiratory phase coordinate. [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/download/38361/42323), [author project](https://vcc.tech/research/2026/TG-Field), [DINO implementation](https://github.com/facebookresearch/dino)

## PMF-STGR

- FDK initializes the reference anatomy. Stage 1 fits positive radiative Gaussians against directly rendered line-integral views. Stages 2 and 3 learn the motion-compensated reference anatomy, nine independent signed Gaussian basis clouds, and the six-layer projection CNN at half and full spatial resolution. The basis clouds have three spatial scales for each XYZ component.
- The CNN predicts the nine coefficients from each measured projection. The resulting backward DVF warps the voxelized reference, which is then projected. Projection L1, D-SSIM, reference subvolume TV, and basis normality follow the paper. Adaptation prunes low-amplitude Gaussians and clones or splits high-gradient Gaussians, halving the two peak amplitudes. The article does not report an augmentation schedule for this method.
- The full-fan schedule uses 5,000/1,000/1,000 updates with batches 1/32/8, a 32-voxel TV crop, the three reported 20³/22³/24³ lattice counts, and 50,000 initial reference kernels for the XCAT settings. The patient configuration raises the reference count to 100,000 and adds 1,000 Stage 2 updates for half-fan scans. The implementation exposes choices for unreported learning rates, CNN strides, covariance initialization and densification thresholds.
- The dynamic voxel projector uses TIGRE on supported CUDA acquisitions and an autograd trilinear midpoint projector on portable runs. The paper reports ODL. The shared radiative rasterizer integrates finite detector rays analytically within a support box computed from projected Gaussian covariance. This substitutes for the authors' custom CUDA rasterizer and voxelizer. [Physics in Medicine & Biology paper and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12340700/)

## Python entry points

- TG-Field uses fit_tg_field(case, TGFieldConfig(...), device). The returned model provides render_phase(label) and render_time(t).
- PMF-STGR uses fit_pmf_stgr(case, PMFSTGRConfig(...), device). The returned model provides render_reference(), render_view(index), render_dvf(index) and render_projection(image). Its RSTAR phase output evaluates the deformation at the mean coefficient of the measured views in that phase.
- Both configurations provide fast() for reduced CPU tests. The reduced schedules, point counts, detector patches and voxel shapes are intended to exercise the model paths. Paper-scale training on the original experimental datasets has not been run. Fitting full-resolution cases can require substantial CUDA time and memory.

