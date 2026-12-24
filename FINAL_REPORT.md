# Neural Temporal Denoising

## Research question

Can a compact causal reconstruction model reduce flicker and ghosting in 1–4 spp Cycles animation while retaining the spatial quality of a matched framewise model? The test compares raw RGB, spatial OIDN, fixed geometric history blending, a framewise U-Net, and recurrent U-Nets with explicit controls for history rejection and the temporal loss.

## Dataset and alignment

The [frozen final manifest](configs/dataset_manifest.json) defines 40 sequences of 24 frames at 256 × 256 and 24 fps. The allocation is by procedural scene family before crops or windows.

| Split | Families | Sequences |
| --- | --- | ---: |
| Train | Studio, mechanism, greenhouse, industrial aisle, kinetic mobiles | 25 |
| Validation | Interior | 5 |
| Test | Outdoor arcade, night courtyard | 10 |

The original studio, mechanism, and interior clips contributed verified noisy RGB, geometry, and OIDN outputs. They are outside the final test set. The other sequences use new scene parameters with camera travel, object motion, changing illumination, specular surfaces, patterned geometry, occlusions, and stationary controls. The 256 spp references are independently seeded. Selected frames have independent 128 and 512 spp renders. Cycles uses fixed sampling with motion blur, depth of field, adaptive sampling, and denoising disabled.

Each compressed frame bundle is paired with a JSON commit record carrying frame and sequence IDs, frozen split, seeds, camera matrices, object transforms, light power, render settings, wall times, and SHA-256. Archives contain scene-linear RGB beauty, OIDN RGB, pixel-center camera-axis depth, geometric world normals, material albedo, validity, object IDs, backward flow, expected prior depth, prior frustum and visibility masks, and the native 4 spp Vector pass. Invalid depth has a zero sentinel with a separate mask. Reference-only diagnostics and Cycles' future vectors stay outside the input tensor.

Current-to-previous flow uses top-left pixel coordinates. For opaque rigid meshes the geometric renderer projects the same object-space surface point into the preceding camera. A prior ray checks visibility, and bilinear reprojection rejects footprints crossing objects or depth discontinuities. At a window start or marked camera cut, an all-false history mask resets previous RGB and hidden features. Normalized GPU sampling also rejects points outside the crop. The scene state is checked across all render roles, while independent sampled object IDs and depth check alignment inside stable regions. Pixel-footprint jitter explains why a beauty sample can straddle a silhouette even when the center guide identifies one surface.

The analytical pilot fixture measured a backward translation of **(−8, +4) px** and native channels **(−8, −4, −4, +8)**. The pilot's coherent moving interiors agreed with the converted Cycles vectors to **0.0054 px at p95**, with zero flow on the stationary control. A clean-process rerender agreed within 1.91e−6 linear RGB for both high-sample buffers. The 72-bundle resume check, corruption recovery, 10-frame budget, and three-scene spatial baselines are preserved alongside the original commit `9c7bc56`.

## Models and protocol

All four arms share one 2,501,900-parameter, five-resolution U-Net with widths 24/48/96/160/224. The framewise arm receives 1/2/4 spp RGB, world normals, albedo, log-depth, a valid-surface mask, and log sample budget. The recurrent arm also receives warped previous predicted RGB and an eight-channel hidden map. The gated arm adds a sigmoid weight for explicit blending between the current prediction and the warped previous prediction. The effective weight is zero outside valid history. The gated reconstruction-only arm isolates the temporal objective. A further inference intervention clears history in the selected model while keeping its learned parameters.

Training uses CUDA bfloat16 autocast, AdamW, two 128 × 128 crops of three consecutive frames, and identical update-indexed random crops and sampling budgets across arms. The reconstruction loss is L1 in compressed linear RGB, `max(x,0)/(1+max(x,0))`. The recurrent and gated objectives add 0.20 times the L1 change in reference-relative residual after warping the preceding residual into the current frame over its valid footprint. Previous predictions provide all recurrent RGB features. The references enter the objective as supervision.

Full validation sequences at 2 spp determine each arm's checkpoint using PSNR minus 40 times warped temporal MAE. Final validation spans all budgets. The temporal configuration minimizes warped temporal MAE among candidates within 0.25 dB PSNR and 0.005 SSIM of the framewise control. The configured fallback uses the checkpoint score when no candidate meets both margins. Validation also selects a fixed history coefficient from 0.35, 0.65, and 0.85 for depth and visibility-gated blending of OIDN frames. Model SHA-256 values, the verified corpus index, and the chosen options are frozen before held-out evaluation.

## Training runs and hardware

Blender 5.1.1 used CUDA path tracing on the RTX 4060 Laptop GPU (8188 MiB, NVIDIA driver 610.91). The workstation had an AMD Ryzen 7 7840HS and 16 GB of installed memory on Windows 11 build 26300. Training ran with Python 3.13.5 and PyTorch 2.8.0+cu128. OIDN ran on the CPU and the silent previews use FFmpeg 8.0.1.

| Arm | Seed | Updates | Selected step | Training wall s | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Framewise U-Net | 24017 | 5,000 | 5,000 | 96.4 | 446 |
| Recurrent U-Net | 24017 | 5,000 | 5,000 | 141.2 | 400 |
| Gated U-Net | 24017 | 5,000 | 4,000 | 131.5 | 432 |
| Gated, reconstruction loss | 24017 | 5,000 | 4,000 | 127.7 | 402 |
| Framewise U-Net | 48211 | 5,000 | 5,000 | 90.6 | 446 |
| Gated U-Net | 48211 | 5,000 | 3,000 | 145.9 | 369 |

The six runs used 12.22 minutes of total training wall time (about 0.204 GPU-hours as an allocation-time upper bound). This includes validation and checkpoint handling. The matched primary arms reached 5,000 updates each. Both gated arms selected step 4,000. Framewise validation PSNR rose by 0.06 dB from steps 4,000 to 5,000, while the recurrent arm gained 0.34 dB. The follow-up compute repeated the framewise control and the selected gated architecture with seed 48211. For both seeds, checkpoint choice preceded test evaluation.

Validation selected the gated arm and a geometric blend coefficient of 0.35. Averaged across the three budgets, the gated model scored 27.38 dB, 0.876 SSIM, and 0.00691 warped temporal MAE. The matched framewise model scored 26.09 dB, 0.802 SSIM, and 0.01533 warped temporal MAE. OIDN scored 34.36 dB and 0.967 SSIM. [Primary lock](benchmarks/locked_selection.json), [second-seed lock](benchmarks/replication_lock.json), [validation metrics](benchmarks/validation_summary.json), [training curves](benchmarks/training), [CUDA and resume smoke checks](benchmarks/smoke_checks.json)

## Measurement

PSNR and Gaussian-window SSIM use the same fixed display transform for all methods and references. The transform clamps negative values, compresses with `x/(1+x)`, and applies the sRGB transfer function. Temporal MAE is the absolute change in display residual between consecutive frames. Warped temporal MAE uses the preceding display residual warped into current space on the fixed geometry mask. Disocclusion MAE uses in-view geometric rejection candidates on moving clips. Model choice uses validation only.

Render timing includes writing temporary EXR passes. Stored OIDN times cover the Blender-bundled 2.4.1 CPU RT filter with four threads, HDR, same-render albedo and normal, and `cleanAux=false`. The learned methods use warmed device inference, synchronized per frame. Fixed blending is charged for OIDN and its recurrent blend. Total latency is measured low-sample rendering plus reconstruction. Reference rendering is timed separately at 256 spp. Batch size, mixed precision, host-versus-device timing, and render startup all affect cross-system comparisons.

Results are averaged over frames within sequences and reported by full scene family. Since clips have equal length, frame means also weight each test clip equally for the main scores. Conditional paired intervals resample complete clips within each of the two held-out families. They quantify sensitivity to this test set. They cannot estimate uncertainty across new scene families or training seeds.

## Locked held-out results

At 2 spp the gated U-Net reduced warped temporal residual by **54.0%** and gained **0.63 dB** against its framewise control. The independent seed repeated the direction of both effects, with **57.1%** lower warped error and **0.37 dB** higher PSNR. Fixed OIDN blending retained the highest spatial scores at all three budgets. At 2 spp its PSNR was 5.45 dB higher than the gated model and its warped temporal MAE was 0.00130 higher.

| Method at 2 spp | PSNR dB | SSIM | Temporal MAE | Warped MAE | Disocclusion MAE | Reconstruct ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 19.10 | 0.417 | 0.08973 | 0.09376 | 0.10538 | 0.00 | 38.99 |
| OIDN | 32.68 | 0.936 | 0.01407 | 0.01420 | 0.03347 | 39.86 | 78.85 |
| Fixed visibility blend | 33.50 | 0.944 | 0.01039 | 0.00970 | 0.03347 | 39.95 | 78.95 |
| Framewise U-Net | 27.42 | 0.833 | 0.01759 | 0.01825 | 0.05009 | 9.14 | 48.13 |
| Recurrent U-Net | 27.57 | 0.852 | 0.01256 | 0.01241 | 0.04996 | 3.20 | 42.19 |
| Gated U-Net | 28.05 | 0.873 | 0.00989 | 0.00840 | 0.05101 | 2.67 | 41.66 |
| Gated, reconstruction loss | 27.59 | 0.866 | 0.01156 | 0.01047 | 0.05438 | 3.21 | 42.20 |
| Gated, history disabled | 27.75 | 0.838 | 0.01850 | 0.01936 | 0.05033 | 2.56 | 41.56 |

The table averages all ten held-out sequences. Disocclusion error uses in-view geometric rejection candidates from moving clips only. The ray checks conservatively reject 2,392 pixel-frame samples even with static geometry across the full corpus, principally at depth boundaries. Those rejections remain in the history masks and the separate geometric-rejection metric. Stationary and lighting-only clips are omitted from the disocclusion MAE so those precision effects are excluded from the newly visible slice. Model predictions and checkpoint selection are unaffected. [All frame-level results](benchmarks/test_frames.csv), [per-sequence and family summary](benchmarks/test_summary.json), [second-seed results](benchmarks/replication_summary.json), [paired clip intervals](benchmarks/paired_uncertainty.json)

| spp | PSNR, framewise / gated / fixed | Warped MAE, framewise / gated / fixed | Render ms | Gated inference ms | Total ms, gated / fixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.12 / 27.24 / 31.65 | 0.02658 / 0.00996 / 0.01101 | 41.95 | 2.36 | 44.31 / 82.32 |
| 2 | 27.42 / 28.05 / 33.50 | 0.01825 / 0.00840 / 0.00970 | 38.99 | 2.67 | 41.66 / 78.95 |
| 4 | 27.96 / 28.17 / 35.35 | 0.01305 / 0.00745 / 0.00846 | 46.27 | 2.71 | 48.97 / 86.34 |

The 256 spp reference took 492.2 ms/frame, or 11.8× as long as the 2 spp gated pipeline at 41.7 ms/frame. Primary gated inference averaged 2.67 ms and the second seed averaged 3.28 ms. Framewise inference varied from 9.14 ms on the primary run to 3.07 ms on the second run, so the relative latency ranking between the U-Nets was run-sensitive. The second seed's 4 spp gated PSNR was 0.41 dB below its framewise control even as its warped temporal MAE improved from 0.01356 to 0.00749. Spatial noninferiority is therefore supported in some conditions and remains unresolved across budgets.

![Measured quality, temporal error, and runtime](docs/figures/quality_speed.png)

Removing the temporal loss increased 2 spp warped MAE from 0.00840 to 0.01047. Disabling history in the gated checkpoint raised it to 0.01936. Learned blending retained a mean weight of 0.67 on valid outdoor arcade history and 0.81 in the night courtyard. The outdoor arcade has smaller gated reprojection residuals at 2 spp (0.00699) than the courtyard (0.00980). The rotating camera exposes sharper mortar and tile edges in the outdoor arcade. OIDN retains these edges more clearly in the paused comparison. In the courtyard, narrow highlights and changing illumination can persist on geometrically valid pixels, and masking newly visible regions still leaves those pixels dependent on the current neural reconstruction. OIDN's 0.03347 disocclusion MAE shows the size of that remaining spatial gap against the gated model's 0.05101.

![Actual browser comparison against OIDN](docs/figures/demo_comparison.jpg)

![Actual browser display of the effective history weight](docs/figures/demo_gate.jpg)

## Verified corpus and reference convergence

The archive inventory contains 960 frame bundles and 3,860 unique seeds. Geometry and compatible sample roles from 72 pilot frames were reused. Across 1,536,475 coherent moving pixel samples, the scaled corpus's native versus analytic flow difference was 0.00498 px at p95. Stable object agreement remained at or above 99.907%, with maximum stable-region p95 depth difference 0.000252 Blender units. The aligned archive pairs occupy 4.77 GiB and summed frame processing took 33.6 minutes.

Across ten convergence frames the 256 vs 512 spp PSNR ranged from 38.21 to 48.10 dB, with display MAE from 0.00213 to 0.00661. The two night-courtyard frames are among the noisiest. Evaluating the same 2 spp predictions against the four independent 512 spp test checks still places OIDN and fixed blending ahead of the gated model in PSNR. The 256 spp target provides a practical reference with measurable residual noise.

![Independent reference convergence checks](docs/figures/reference_convergence.png)

![Primary training curves](docs/figures/learning_curves.png)

The verified resume skipped all 960 frames. A cold rerender of studio frame 8 without the pilot matched the 256 and 512 spp buffers within 3.34e−6 maximum absolute linear RGB difference. Rebuilding a single mmap pack after cache cleanup reproduced the selected model's 24 outdoor arcade frames to within 0.0008 dB of benchmark PSNR. The Windows launcher opened the local demo in Chrome, and browser checks exercised playback, frame stepping, drag split, zoom, method and budget selection, and the error, gate, and disocclusion views.

[Corpus integrity and checksums](benchmarks/dataset_audit.json), [dataset replay](benchmarks/dataset_replay.json), [model replay](benchmarks/replay.json), [browser check](benchmarks/browser_check.json), [silent showcase](docs/media/ntd_showcase.mp4), [release checksums](benchmarks/release_assets.json)

## Limits of the comparison

The clips last one second and contain procedural opaque rigid meshes. Deformation, volumetrics, transparent surfaces, motion blur, long-term recurrent drift, and authored camera cuts are outside the held-out scene coverage. The cut reset and crop boundary behavior are exercised in the sampler tests. First-surface visibility describes where the tracked geometry was visible. Specular transport, moving shadows, and changes in illumination can still change the radiance at a geometrically valid location.

Only the framewise and selected gated arms have two seeds. The other ablations use seed 24017. OIDN uses its bundled trained filter and Cycles' sample-aligned denoising passes. The neural arms share deterministic pixel-center guides and this experiment's training data. Consequently, comparisons with OIDN measure the end-to-end methods with their respective guide paths. Hardware timing is specific to the measured Windows workstation, 256-square frames, and the stated synchronization policy.

## Reproducibility and Phase 1 provenance

The live numeric bundles are in `artifacts/dataset/frames/<sequence>/<frame>.npz`. HWC RGB and 2D flow are float32. Geometric normal and albedo are float16. Masks are boolean and object IDs are sequence-local uint16. The verified packing step writes mmap files with compressed-linear RGB, geometry, full-precision flow, and conservative history masks. Packs are regenerated from the lossless bundles and are excluded from Git. Split filtering precedes every training draw. Each temporal crop applies the same spatial window to all frames and channels and masks samples leaving the crop.

The original report, data dictionary, planning decisions, and commands are available at commit `9c7bc56`. Its aggregate and frame-wise numbers, motion figures, render budget, and silent previews are retained in [benchmarks/pilot](benchmarks/pilot). The final allocation moves the inspected mechanism family into train and reserves outdoor arcades and night courtyards for untouched evaluation. The renderer was relocated into the `ntd` package after rendering. Its compatibility manifest accepts the earlier fingerprint only for the recorded relocation, so valid archives can resume without re-rendering.

The historical pilot can still be regenerated or verified on the same toolchain.

```powershell
.\.venv\Scripts\python.exe -m ntd.pilot_cli calibrate
.\.venv\Scripts\python.exe -m ntd.pilot_cli profile
.\.venv\Scripts\python.exe -m ntd.pilot_cli pilot
.\.venv\Scripts\python.exe -m ntd.pilot_cli pilot
.\.venv\Scripts\python.exe -m ntd.pilot_cli frame --output pilot/repeat --sequence studio_01 --frame 8
.\.venv\Scripts\python.exe -m ntd.pilot_cli evaluate
.\.venv\Scripts\python.exe -m ntd.pilot_cli verify
```

## References and software

The recurrent Monte Carlo reconstruction work motivates causal temporal comparisons. The Disney paper studies ragged neighborhoods in deep compositing. Here each pixel carries a flat RGB estimate and one primary-surface feature record. [Chaitanya et al.](https://research.nvidia.com/publication/2017-07_interactive-reconstruction-monte-carlo-image-sequences-using-recurrent), [Zhang et al.](https://studios.disneyresearch.com/2026/07/16/ragged-neighborhood-attention-for-spatiotemporal-neural-denoising-of-deep-monte-carlo-renderings/)

Scene assets are original Blender procedural geometry. Blender/Cycles, the Blender-bundled Apache-2.0 OIDN runtime, and the installed GPL-enabled FFmpeg build run as local dependencies. The release bundles contain project outputs and model weights. License notices for the installed Python packages remain with each distribution, including PyTorch's BSD-3-Clause and Pillow's MIT-CMU notices. [Intel Open Image Denoise](https://github.com/RenderKit/oidn), [Blender render pass documentation](https://docs.blender.org/manual/en/5.1/render/layers/passes.html)

## Résumé bullet

- Built and benchmarked 2.50M-parameter CUDA denoisers on 960 procedural Cycles frames, reducing 2 spp warped temporal error by 54–57% versus matched framewise models across two seeds.
