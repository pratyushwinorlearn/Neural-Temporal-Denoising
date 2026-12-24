# Neural Temporal Denoising

We tested whether a small U-Net can use earlier frames to reduce flicker in low-sample Cycles renders. The dataset has 960 frames, with whole scene families assigned to train, validation, or test. We compared 2.50M-parameter framewise, recurrent, and gated U-Nets with raw RGB, OIDN, and fixed temporal blending.

At 2 spp, the gate cut warped temporal error by 54.0% in the main run and 57.1% in a repeat with a different seed, both against the framewise U-Net. Rendering and reconstruction took 41.7 ms per frame in the main gated run. Fixed OIDN blending led on spatial quality with 33.50 dB PSNR. The gated model scored 28.05 dB.

![Crops from the held-out test clips](docs/figures/heldout_crops.png)

[Final report](FINAL_REPORT.md) · [Held-out metrics](benchmarks/test_summary.json) · [Dataset manifest](configs/dataset_manifest.json) · [Checkpoint and demo archives](benchmarks/release_assets.json)

## Open the local demo

Double-click [Launch Demo.cmd](<Launch Demo.cmd>) to open the viewer on localhost. Pause on any frame, zoom in, or drag the divider to compare two methods on that frame. You can also show error against the reference, the learned history weight, or newly visible pixels. On a fresh checkout, unpack `ntd-demo-assets.zip` in the repository root or build the demo assets with the commands below. The [12-second silent video](docs/media/ntd_showcase.mp4) shows four held-out clips.

## Reproduce on Windows

You'll need Blender 5.1.1 with its bundled OIDN DLL, CPython 3.13, and an RTX 4060 with CUDA. Put FFmpeg and FFprobe on PATH, then open PowerShell in the repository root.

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

If Blender is installed elsewhere, pass `-Blender 'D:\path\blender.exe'` to the render script. Render and training jobs resume from verified files. Run validation before the test command so it can lock the model selection. To replay the committed benchmark, run `python -m ntd.replay` in the original workspace with the verified dataset and saved checkpoints.

Git ignores the generated data, optimizer state, web atlases, and release ZIPs. The local release folder has separate ZIPs for the clips, inference checkpoints, and demo assets, with a checksum for each. Renders made on another machine or driver may differ at floating-point precision. Check the frame archives against the hashes in the [dataset audit](benchmarks/dataset_audit.json).

If you've cleared the cache, run `python -m ntd.packing --sequence outdoor_arcade_02` to rebuild the one clip used for replay, then run `python -m ntd.replay`. To retrain, rebuild the full memory-mapped cache with `python -m ntd.packing`. The demo plays from its exported atlases.

To rerender one reference frame from scratch, run `./scripts/Render-Dataset.ps1 -Sequence studio_01 -Convergence -Output artifacts/dataset-replay -Pilot artifacts/no-pilot`.
