# Initial validation on the local CUDA host

These checks validate the implementation, not the outcome of the formal
two-case experiment. The frozen full matrix is run separately.

| Original-grid FDK check | Round 5 synthetic | Real / assumed phases |
|---|---:|---:|
| Prior relative L2 | 2.923e-7 | 9.970e-7 |
| Phase 1 relative L2 | 7.780e-7 | 0 |
| One full-grid outer iteration (s) | 48.18 | 31.73 |
| Peak device memory sampled (MiB, device-wide) | 8663 | 6809 |

Both data adapters found 600 views. Round 5 counts by state were
`20,80,80,40,80,80,40,80,80,20`. Real phase counts were
`28,62,60,60,61,58,61,60,60,62,28`; every-fifth within phase yielded
483 fit and 117 independent held-out views.

On the moving-sphere test, recovered X centers were −4.984, −0.014 and
5.025 mm for nominal −5, 0 and 5 mm. The maximum relative measured
Siddon/matched dot-product discrepancy over six test angles was 0.43%.
The controlled SART update decreased the residual at all six angles.

An independently regenerated Round 5 phase 1 reference differed from the
legacy GT by 0.16449 relative L2. The reference workflow therefore generates
all ten same-phase full-angle FDK targets from the registered source CTs.
The real support sensitivity check found that widening the FDK support
changed center-detector residual from 0.569 to 0.813 despite only
2.216e-5 relative L2 change in the exported heart window. Projection
agreement therefore cannot be inferred from cropped images alone.

No single-round smoke value is treated as a formal comparison or evidence
that PICCS beats FDK or TV. The evidence files, reconstructions, and local
reports are in the ignored `runs/` tree.
