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

## Measurement

PSNR and Gaussian-window SSIM use the same fixed display transform for all methods and references. The transform clamps negative values, compresses with `x/(1+x)`, and applies the sRGB transfer function. Temporal MAE is the absolute change in display residual between consecutive frames. Warped temporal MAE uses the preceding display residual warped into current space on the fixed geometry mask. Disocclusion MAE is absolute display error on newly visible in-view pixels. Model choice uses validation only.

Render timing includes writing temporary EXR passes. Stored OIDN times cover the Blender-bundled 2.4.1 CPU RT filter with four threads, HDR, same-render albedo and normal, and `cleanAux=false`. The learned methods use warmed device inference, synchronized per frame. Fixed blending is charged for OIDN and its recurrent blend. Total latency is measured low-sample rendering plus reconstruction. Reference rendering is timed separately at 256 spp. Batch size, mixed precision, host-versus-device timing, and render startup all affect cross-system comparisons.

Results are averaged over frames within sequences and reported by full scene family. Since clips have equal length, frame means also weight each test clip equally for the main scores. Conditional paired intervals resample complete clips within each of the two held-out families. They quantify sensitivity to this test set. They cannot estimate uncertainty across new scene families or training seeds.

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
