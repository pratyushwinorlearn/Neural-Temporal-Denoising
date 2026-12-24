# Neural Temporal Denoising

## Research question

Can a small causal U-Net reduce flicker and ghosting in 1–4 spp Cycles animation and still match a framewise U-Net on spatial quality? We compared raw RGB, OIDN, fixed blending based on geometry, and framewise and recurrent U-Nets. The recurrent variants test the effects of history rejection and the temporal loss separately.

## Dataset and alignment

We rendered 40 sequences of 24 frames at 256 × 256 and 24 fps. We assigned entire procedural scene families to splits before taking any crops or frame windows. [Dataset manifest](configs/dataset_manifest.json)

| Split | Families | Sequences |
| --- | --- | ---: |
| Train | Studio, mechanism, greenhouse, industrial aisle, kinetic mobiles | 25 |
| Validation | Interior | 5 |
| Test | Outdoor arcade, night courtyard | 10 |

We reused verified noisy RGB, geometry, and OIDN outputs from pilot clips in the studio, mechanism, and interior families. Those families are in training or validation. New scene settings cover camera travel, moving objects, changing light, specular surfaces, patterned geometry, and occlusions. The dataset also includes stationary controls. We seeded the 256 spp references independently and rendered selected frames again at 128 and 512 spp with their own seeds. Cycles used fixed sampling with motion blur, depth of field, adaptive sampling, and denoising disabled.

Each compressed frame archive has a JSON record with its frame and sequence IDs, split, seeds, camera matrices, object transforms, light power, render settings, wall times, and SHA-256. The archive holds scene-linear beauty RGB and OIDN RGB, camera-axis depth at pixel centers, world-space geometric normals, material albedo, a validity mask, and object IDs. It also stores backward flow, expected depth in the previous frame, masks for the previous camera frustum and visibility, and the native 4 spp Vector pass. A separate mask marks invalid depth, which we store as zero. We reserve reference-only diagnostics and Cycles' future vectors for analysis.

Backward flow maps the current frame to the previous one in pixel coordinates measured from the top left. For opaque rigid meshes, the renderer projects the same surface point into the previous camera and casts a ray to check whether it was visible. Bilinear reprojection rejects samples that cross objects or depth jumps. At the start of a window or at a marked camera cut, an all-false history mask clears the previous RGB and hidden features. The GPU sampler also rejects points outside the crop.

We check scene state across render passes and use independently sampled object IDs and depth to check alignment in stable regions. A jittered beauty sample can land on the far side of a silhouette from the pixel-center guide.

The pilot fixture measured a backward translation of (−8, +4) px and native channels of (−8, −4, −4, +8). On coherent moving regions, the difference from the converted Cycles vectors was 0.0054 px at p95. The stationary control gave zero flow. Rerendering in a fresh process reproduced both high-sample buffers within 1.91e−6 in linear RGB. Commit `9c7bc56` records the 72-bundle resume check, corruption recovery, 10-frame render budget, and spatial baselines from three scenes.

## Models and protocol

All four variants use the same five-resolution U-Net with 2,501,900 parameters and widths of 24/48/96/160/224. The framewise model takes RGB at 1/2/4 spp, world-space normals, albedo, log-depth, a valid-surface mask, and the log sample budget. The recurrent model also takes the previous predicted RGB and an eight-channel hidden map, both warped into the current frame. The gated model uses a sigmoid weight to blend the current prediction with the warped one. That weight is zero wherever history is invalid.

To measure the contribution of the temporal loss, we also trained a gated model with only the reconstruction loss. In a separate test, we cleared history at inference time and kept the selected model's learned weights.

We trained with CUDA bfloat16 autocast and AdamW. Each update uses two 128 × 128 crops, each spanning three consecutive frames. Every variant sees the same random crops and sample budgets at a given update. The reconstruction loss is L1 in compressed linear RGB, `max(x,0)/(1+max(x,0))`. For the runs with temporal supervision, we warp the previous prediction's error into the current frame and add 0.20 times its L1 difference from the current error over valid history. Previous predictions supply all recurrent RGB features. We use the references to compute the losses.

We picked checkpoints on full validation sequences at 2 spp, using PSNR minus 40 times warped temporal MAE as the score. We then validated across all three sample budgets. Among temporal models within 0.25 dB PSNR and 0.005 SSIM of the framewise control, we picked the one with the lowest warped temporal MAE. If no model met both margins, the checkpoint score would decide. For fixed blending of OIDN frames, validation compared history weights of 0.35, 0.65, and 0.85 with depth and visibility checks. Before evaluating the test set, we recorded the model SHA-256 values, verified dataset index, and selected settings.

## Training runs and hardware

Blender 5.1.1 rendered with CUDA on an RTX 4060 Laptop GPU (8188 MiB, NVIDIA driver 610.91). The machine ran Windows 11 build 26300 on an AMD Ryzen 7 7840HS with 16 GB of installed memory. We trained with Python 3.13.5 and PyTorch 2.8.0+cu128, ran OIDN on the CPU, and encoded the silent previews with FFmpeg 8.0.1.

| Arm | Seed | Updates | Selected step | Training wall s | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Framewise U-Net | 24017 | 5,000 | 5,000 | 96.4 | 446 |
| Recurrent U-Net | 24017 | 5,000 | 5,000 | 141.2 | 400 |
| Gated U-Net | 24017 | 5,000 | 4,000 | 131.5 | 432 |
| Gated, reconstruction loss | 24017 | 5,000 | 4,000 | 127.7 | 402 |
| Framewise U-Net | 48211 | 5,000 | 5,000 | 90.6 | 446 |
| Gated U-Net | 48211 | 5,000 | 3,000 | 145.9 | 369 |

The six runs took 12.22 minutes in total, including validation and checkpoint handling. That gives an upper bound of about 0.204 GPU-hours. All six runs completed 5,000 optimizer updates. The release audit checks the training curves and each final optimizer parameter counter, and matches the selected checkpoint hashes with the pre-test locks. Validation picked step 4,000 for the two primary gated variants. Between steps 4,000 and 5,000, validation PSNR rose by 0.06 dB for the framewise model and 0.34 dB for the recurrent one. We repeated the framewise control and the selected gated architecture with seed 48211. For both seeds, we chose the checkpoints before evaluating the test set. [Release audit](benchmarks/release_audit.json)

On validation, the gate won among the learned models and the fixed blend used a weight of 0.35. Across the three sample budgets, the gated model averaged 27.38 dB PSNR, 0.876 SSIM, and 0.00691 warped temporal MAE. The framewise model averaged 26.09 dB, 0.802, and 0.01533 on those same metrics. OIDN reached 34.36 dB PSNR and 0.967 SSIM. [Primary lock](benchmarks/locked_selection.json), [second-seed lock](benchmarks/replication_lock.json), [validation metrics](benchmarks/validation_summary.json), [training curves](benchmarks/training), [CUDA and resume smoke checks](benchmarks/smoke_checks.json)

## Measurement

To compute PSNR and Gaussian-window SSIM, we apply the same display transform to every prediction and reference. It clamps negative values, compresses with `x/(1+x)`, and applies the sRGB transfer function. Temporal MAE averages the absolute change in prediction error from one frame to the next. For warped temporal MAE, we first align the previous frame's error to the current frame and use the fixed geometry mask. Disocclusion MAE measures error where the geometry check rejects pixels inside the previous view on moving clips.

Render times include writing the temporary EXRs. We timed Blender's bundled OIDN 2.4.1 CPU RT filter with four threads, HDR, albedo and normals from the same render, and `cleanAux=false`. For the learned models, we warmed up the GPU and synchronized after each frame. Fixed blending time includes the OIDN pass and the blend with the previous frame. Total latency adds the low-sample render and reconstruction times. We timed 256 spp reference renders separately. When comparing machines, account for batch size, mixed precision, host versus device timing, and render startup.

We average results over frames within each sequence and also report scores by scene family. All clips have the same length, so the overall frame averages give each test clip equal weight. The paired intervals resample whole clips within each of the two held-out families. They show how sensitive the results are to the clips in this test set. Uncertainty across new families or training seeds remains open.

## Held-out results

At 2 spp, the gated U-Net cut warped temporal error by 54.0% and gained 0.63 dB PSNR over the framewise model. With a different seed, the gains were 57.1% and 0.37 dB. For each seed, the release audit recomputed the reduction from the mean warped temporal MAE over the same 230 noninitial frames per model. Fixed OIDN blending had the best spatial scores at all three sample budgets. At 2 spp it scored 5.45 dB above the gated model in PSNR and had 0.00130 higher warped temporal MAE.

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

These scores average ten held-out sequences. Across the full dataset, the ray checks rejected 2,392 pixel-frame samples in scenes with static geometry, mostly at depth boundaries. We kept those rejections in the history masks and counted them in the geometric-rejection metric. For disocclusion MAE, we left out stationary and lighting-only clips, where those rejections come from numerical precision. We applied that rule when aggregating the saved frame scores after checkpoint selection. [Frame-level results](benchmarks/test_frames.csv), [results by sequence and family](benchmarks/test_summary.json), [second-seed results](benchmarks/replication_summary.json), [paired clip intervals](benchmarks/paired_uncertainty.json)

| spp | PSNR, framewise / gated / fixed | Warped MAE, framewise / gated / fixed | Render ms | Gated inference ms | Total ms, gated / fixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.12 / 27.24 / 31.65 | 0.02658 / 0.00996 / 0.01101 | 41.95 | 2.36 | 44.31 / 82.32 |
| 2 | 27.42 / 28.05 / 33.50 | 0.01825 / 0.00840 / 0.00970 | 38.99 | 2.67 | 41.66 / 78.95 |
| 4 | 27.96 / 28.17 / 35.35 | 0.01305 / 0.00745 / 0.00846 | 46.27 | 2.71 | 48.97 / 86.34 |

Rendering and reconstruction at 2 spp averaged 41.7 ms per frame for the gated model and 78.9 ms for fixed OIDN blending. The 256 spp reference render took 492.2 ms per frame at a higher sample budget. Gated inference averaged 2.67 ms on the first run and 3.28 ms on the second. Framewise inference went from 9.14 ms to 3.07 ms, so the latency ranking changed between runs.

At 4 spp with the second seed, the gate cut warped temporal MAE from 0.01356 to 0.00749 and lost 0.41 dB PSNR against the framewise model. The gate held spatial quality in some settings. Whether it can do so across sample budgets is still open.

![Measured quality, temporal error, and runtime](docs/figures/quality_speed.png)

At 2 spp, dropping the temporal loss raised warped MAE from 0.00840 to 0.01047. Turning off history in the selected checkpoint raised it to 0.01936. The gate gave valid history an average weight of 0.67 in the outdoor arcade and 0.81 in the night courtyard. Its warped residual was lower in the arcade (0.00699) than in the courtyard (0.00980).

As the camera turns in the arcade, OIDN preserves the mortar and tile edges more clearly in the paused comparison. In the courtyard, a pixel can still have valid geometry when a narrow highlight shifts or the lighting changes. For a newly visible pixel, the gated model has to reconstruct from the current frame. OIDN scored 0.03347 on disocclusion MAE and the gated model scored 0.05101.

![Paused comparison of OIDN and the gated U-Net](docs/figures/demo_comparison.jpg)

![Learned history weight in the night courtyard](docs/figures/demo_gate.jpg)

## Dataset checks and reference noise

The dataset has 960 frame bundles and 3,860 unique seeds. We reused geometry and compatible render passes from 72 pilot frames. Across 1,536,475 pixel samples from regions with consistent motion, the p95 difference between native Cycles motion vectors and analytic flow was 0.00498 px. In stable regions, object IDs agreed at least 99.907% of the time and the largest p95 depth difference was 0.000252 Blender units. The paired archives take up 4.77 GiB. Processing time across all frames totaled 33.6 minutes.

On the ten frames we rendered at both 256 and 512 spp, PSNR between the renders ranged from 38.21 to 48.10 dB and display MAE from 0.00213 to 0.00661. The two night-courtyard frames were among the noisiest. The 256 spp references still have measurable noise. For the four test frames with independent 512 spp renders, we rescored the same 2 spp predictions. OIDN and fixed blending still ranked above the gate in PSNR.

![Independent reference convergence checks](docs/figures/reference_convergence.png)

![Primary training curves](docs/figures/learning_curves.png)

The resume check verified and skipped all 960 frames. Rerendering studio frame 8 from scratch reproduced the 256 and 512 spp buffers with a maximum absolute difference of 3.34e−6 in linear RGB. After clearing the cache, we rebuilt one memory-mapped pack and replayed the selected model on 24 outdoor arcade frames. PSNR was within 0.0008 dB of the benchmark. The Windows launcher opened the demo in Chrome, where we tested playback, frame stepping, the draggable split, zoom, method and sample selection, and the error, gate, and disocclusion views.

For the release check, we cloned the repository locally, installed the pinned replay dependencies in a fresh virtual environment, and extracted the checksummed assets. All seven tests passed, and the training audit reproduced the six original optimizer counts and checkpoint hashes. The released 24-frame sample replayed on CUDA with a maximum PSNR deviation of 0.00094 dB. The local viewer also served the packaged frame atlas. [Clean checkout verification](benchmarks/clean_release_check.json)

[Corpus integrity and checksums](benchmarks/dataset_audit.json), [dataset replay](benchmarks/dataset_replay.json), [model replay](benchmarks/replay.json), [browser check](benchmarks/browser_check.json), [silent showcase](docs/media/ntd_showcase.mp4), [release checksums](benchmarks/release_assets.json)

## Limits of the comparison

The held-out clips last one second and use rigid, opaque procedural meshes. That limits the results to short sequences with this kind of geometry. Deformation, volumetrics, transparency, motion blur, long-term recurrent drift, and authored camera cuts remain open. Sampler tests cover cut resets and crop boundaries. The visibility check tracks the first surface hit by the camera ray. Reflections, moving shadows, and changes in lighting can still change the color at that surface.

The framewise and selected gated models ran with two seeds. The remaining ablations used seed 24017. OIDN uses its bundled trained filter and Cycles' sample-aligned denoising passes. The U-Nets share deterministic pixel-center guides and the same training data. The OIDN comparison therefore includes differences in how each method gets its guides. Timings apply to 256 × 256 frames on this Windows machine with the synchronization described above.

## Reproducibility and Phase 1 provenance

Find the numeric frame bundles at `artifacts/dataset/frames/<sequence>/<frame>.npz`. RGB in HWC order and 2D flow use float32. Geometric normals and albedo use float16. Masks are boolean, and uint16 object IDs are local to each sequence. The packing step verifies the lossless bundles and writes memory-mapped files with compressed linear RGB, geometry, full-precision flow, and conservative history masks. Git ignores these files because the bundles can rebuild them. Each training draw filters by split first. Crops use the same window for every frame and channel, with a mask for samples that leave that window.

Commit `9c7bc56` has the original report, data dictionary, planning decisions, and commands. We kept the pilot's average and per-frame numbers, motion figures, render budget, and silent previews in [benchmarks/pilot](benchmarks/pilot). We moved the mechanism family into training after inspecting it. The outdoor arcade and night courtyard families stayed reserved for test. After rendering, we moved the renderer into the `ntd` package. The compatibility manifest recognizes the earlier fingerprint for that move alone, so the completed archives can still pass the resume check.

### Full run on Windows

The release replay uses the saved weights and one test clip. Follow the [README](README.md#replay-the-frozen-checkpoint-on-windows) for that procedure. To reproduce the full experiment, use Blender 5.1.1 with its bundled OIDN DLL, CPython 3.13, and an NVIDIA GPU with CUDA and bfloat16 support. Put FFmpeg and FFprobe on PATH. From a clean checkout in PowerShell, run the commands below. Use a separate output directory when a prior run's dataset or checkpoint hashes differ.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-cuda.txt -r configs/requirements-plots.txt

.\scripts\Render-Dataset.ps1
.\.venv\Scripts\python.exe -m ntd.packing
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m ntd.train --smoke --steps 30 --out artifacts/smoke
.\.venv\Scripts\python.exe -m ntd.train

$run = 'artifacts/reproduction'
.\.venv\Scripts\python.exe -m ntd.benchmark validation --out $run
.\scripts\Train-Replication.ps1 -Benchmarks $run
.\.venv\Scripts\python.exe -m ntd.benchmark test --out $run
.\.venv\Scripts\python.exe -m ntd.replication test --benchmarks $run
.\.venv\Scripts\python.exe -m ntd.replay --benchmarks $run
.\.venv\Scripts\python.exe -m ntd.analyze --benchmarks $run --figures artifacts/reproduction/figures
.\.venv\Scripts\python.exe -m ntd.showcase --benchmarks $run
& '.\Launch Demo.cmd'
```

For a non-default Blender install, pass `-Blender 'D:\path\blender.exe'` to the render script. To render a single reference frame without the pilot, use `./scripts/Render-Dataset.ps1 -Sequence studio_01 -Convergence -Output artifacts/dataset-replay -Pilot artifacts/no-pilot`. Independent renders can differ at floating-point precision on other drivers and machines.

### Pilot commands

Use the same toolchain to rebuild or verify the pilot.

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

Chaitanya et al.'s work on recurrent Monte Carlo reconstruction motivated the causal comparison. Zhang et al. study ragged neighborhoods for deep compositing. In this project, each pixel has a flat RGB estimate and one set of features for its primary surface. [Chaitanya et al.](https://research.nvidia.com/publication/2017-07_interactive-reconstruction-monte-carlo-image-sequences-using-recurrent), [Zhang et al.](https://studios.disneyresearch.com/2026/07/16/ragged-neighborhood-attention-for-spatiotemporal-neural-denoising-of-deep-monte-carlo-renderings/)

We built the scenes from original procedural geometry in Blender. The ZIPs contain project outputs, project configuration, and model weights. They ship without third-party executables, Python wheels, or fonts. Blender uses the GPL, OIDN 2.4.1 uses Apache-2.0, and the local FFmpeg build has GPL features enabled. The installed Python packages carry their own notices, including BSD licenses for PyTorch, NumPy, SciPy, scikit-image, and OpenEXR, and MIT-CMU for Pillow. The original project software is MIT-licensed. See the [licensing notice](NOTICE.md) for research artifacts and dependency requirements. [Blender licensing](https://docs.blender.org/manual/en/latest/getting_started/about/license.html), [OIDN 2.4.1 license](https://github.com/RenderKit/oidn/blob/v2.4.1/LICENSE.txt), [FFmpeg licensing](https://ffmpeg.org/legal.html), [Blender render pass documentation](https://docs.blender.org/manual/en/5.1/render/layers/passes.html)

## Résumé bullet

- Built 2.50M-parameter CUDA denoisers and a 960-frame procedural Cycles dataset. On held-out clips at 2 spp, the gated model cut warped temporal error by 54–57% against the matched framewise model across two seeds.
