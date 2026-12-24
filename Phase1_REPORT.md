# Phase 1 report

The pilot contains 72 verified frames in three split-isolated families. Each frame has raw 1, 2 and 4 spp beauty, a separately seeded 128 spp reference, and three spatial OIDN outputs. Three frames also have an independent 256 spp reference. The measurements characterize this pilot and support a later controlled temporal experiment.

![Actual raw, OIDN and reference crops](results/comparison_crops.png)

## Hardware and methods

Windows 11 build 26300, Ryzen 7 7840HS, 16 GB installed RAM, and RTX 4060 Laptop GPU with 8188 MiB VRAM and driver 610.91. Blender 5.1.1 debug output explicitly records CUDA path tracing on the RTX 4060 with the CPU render device disabled. The project Python 3.13.5 environment ran PyTorch 2.8.0 with CUDA 12.8 and moved a two-frame DataLoader batch to that GPU. [Hardware and software versions](results/hardware.json), [verification evidence](results/verification.json)

All Cycles jobs used fixed sample counts and disabled denoising, adaptive sampling, and motion blur. The spatial baseline calls Blender's bundled OIDN 2.4.1 CPU RT filter with four threads, HDR mode, and Cycles' albedo and normal from the same noisy render. Timing covers filter creation, configuration, execution, and input preparation. It excludes the one-time device initialization. Render timings include writing the temporary EXR.

## Alignment and motion

- Validated shapes, finite values, frame IDs, frozen family splits, causal loader windows, and 291 distinct seeds. The noisy and reference roles shared frame, object state, camera, and lighting. Native object IDs agreed with the pixel-center guides at every tested stable interior pixel. The maximum stable-region 95th-percentile depth difference was 0.000157 Blender units.
- The orthographic translation fixture measured a backward displacement of `(-8, +4)` pixels in top-left coordinates and native Cycles channels of `(-8, -4, -4, +8)`. Across 827,310 coherent moving interior samples in the pilot, analytic flow and converted Cycles flow differed by 0.0054 pixels at the 95th percentile. The stationary interior had zero flow.
- The visible-history checks found 11,994 in-view disoccluded pixels across consecutive pairs, 2,386 valid current pixels outside the prior view, and 563,311 current pixels with no primary surface across all 72 frames. The depth images show discontinuities at object edges and the archive stores invalid geometric depth as zero with a separate mask.
- Visual inspection checked the revealed background strip in the analytical fixture, rejection around the moving studio orb and plinth boundaries, and the stationary interior's aligned slats. The moving mechanism retains highlight disagreement on some geometrically visible surfaces. On usable pixels moving by at least half a pixel, mean frame-wise high-sample display MAE dropped from 0.0109 to 0.0050 after warping in the studio and from 0.0716 to 0.0491 in the mechanism.
- A clean-process rerender of studio frame 8 reproduced both references within 1.91e-6 maximum absolute linear RGB difference. The full repeat launch verified and skipped all 72 frames. A deliberately corrupted scratch archive was regenerated and passed its checksum. [Calibration](results/calibration.png), [studio reprojection](results/studio_01_reprojection.png), [interior reprojection](results/interior_01_reprojection.png), [mechanism reprojection](results/mechanism_01_reprojection.png), [frame-pair diagnostics](results/motion.json)

## Spatial baseline

Frame-wise PSNR and Gaussian-window SSIM use fixed display RGB scaled to [0,1]. Temporal MAE is the mean absolute change in display residual against the reference between consecutive frames. The table averages each metric over frames within a sequence. The CSV also includes temporal error after warping previous-frame residuals on geometrically safe history and per-frame absolute error on disoccluded pixels. Arrows indicate raw → OIDN. [Frame metrics](results/frame_metrics.csv), [metric definitions and aggregates](results/metrics.json)

| Sequence | spp | PSNR, dB | SSIM | Temporal MAE |
| --- | ---: | ---: | ---: | ---: |
| studio_01 | 1 | 16.23 → 32.85 | 0.289 → 0.945 | 0.1115 → 0.0127 |
| studio_01 | 2 | 20.11 → 34.59 | 0.433 → 0.955 | 0.0733 → 0.0106 |
| studio_01 | 4 | 24.34 → 36.13 | 0.608 → 0.963 | 0.0459 → 0.0089 |
| interior_01 | 1 | 15.62 → 32.28 | 0.165 → 0.952 | 0.1368 → 0.0136 |
| interior_01 | 2 | 20.29 → 34.06 | 0.339 → 0.961 | 0.0837 → 0.0118 |
| interior_01 | 4 | 24.74 → 36.26 | 0.544 → 0.970 | 0.0517 → 0.0100 |
| mechanism_01 | 1 | 17.42 → 30.09 | 0.430 → 0.937 | 0.0931 → 0.0145 |
| mechanism_01 | 2 | 21.09 → 31.47 | 0.555 → 0.949 | 0.0618 → 0.0128 |
| mechanism_01 | 4 | 24.42 → 32.73 | 0.678 → 0.959 | 0.0416 → 0.0112 |

Across the nine sequence and sampling-budget combinations, mean low-sample render time ranged from 28 to 42 ms per frame. Mean OIDN time ranged from 39 to 61 ms. Mean 128 spp render time across the pilot was 206 ms. OIDN reduced spatial noise and the measured temporal residual in each pilot clip. The 1 spp crops still show softened reflections and edges.

## Reference convergence

The 128 and 256 spp buffers use independent seeds on the same frame and settings.

| Sequence | Frame | PSNR, dB | SSIM | Display MAE | Render ms, 128 / 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| studio_01 | 8 | 41.03 | 0.9714 | 0.00424 | 184 / 340 |
| interior_01 | 12 | 41.65 | 0.9798 | 0.00481 | 206 / 392 |
| mechanism_01 | 12 | 37.92 | 0.9741 | 0.00524 | 181 / 329 |

The mechanism shows the largest reference discrepancy among these samples. The 128 spp targets still contain sampling noise. Specs with glossy transport or hard indirect lighting need additional convergence checks before drawing small quality differences from large runs.

## Render and storage budget

The ten profiled frames included three convergence frames. The seven standard bundles averaged 1.45 s and 4.99 MiB each. At that rate, the 40-sequence allocation would take **23.3 min and 4.67 GiB** for 960 standard frame bundles at the pilot resolution. Charging every frame at the slowest and largest measured costs gives 33.0 min and 5.94 GiB. New families, extra high-sample references, and different resolutions can change that estimate.

The pilot bundles total 361.8 MiB and 117.4 s of summed frame processing, including guides, all render roles, OIDN, and compression. The estimate excludes environment and preview-encoding overhead. [Ten-frame profile](results/profile.json), [frozen scale plan](scale_manifest.json)

The three [silent MP4s](README.md#clips) show raw 1 spp, OIDN 1 spp, and 128 spp side by side. Each contains 24 video frames at 24 fps. The learned model, broader family evaluation, and training are reserved for later phases.
