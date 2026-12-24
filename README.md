# Neural Temporal Denoising

Can a motion-aware neural denoiser stabilize low-sample path-traced animation? This project renders a 960-frame, family-disjoint Cycles dataset and benchmarks 2.50M-parameter framewise, recurrent, and gated U-Nets against raw RGB, OIDN, and fixed temporal blending.

![Held-out animation crops from the measured benchmark](docs/figures/heldout_crops.png)

[Final report](FINAL_REPORT.md) · [Held-out metrics](benchmarks/test_summary.json) · [Dataset manifest](configs/dataset_manifest.json) · [Checkpoint and demo archives](benchmarks/release_assets.json)

## Open the local demo

Double-click [Launch Demo.cmd](<Launch Demo.cmd>). It opens the loopback-only viewer with frame-locked comparison, stepping, zoom, reference error, learned gate, and disocclusion. In a fresh checkout, unpack `ntd-demo-assets.zip` into the repository root or regenerate the assets below. The [12-second silent showcase](docs/media/ntd_showcase.mp4) uses actual held-out predictions.

## Reproduce on Windows

Use Blender 5.1.1, CPython 3.13, an RTX 4060 CUDA device, and FFmpeg/FFprobe on PATH. The Blender install must include its bundled OIDN DLL. Run from the repository root in PowerShell.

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

Supply `-Blender 'D:\path\blender.exe'` to use an installation outside the default location. Rendering and training resume from verified artifacts. Validation freezes selection before the test command. For replay against the committed benchmark, run `python -m ntd.replay` in the original workspace with its verified corpus and saved checkpoints.

Generated numeric data, optimizer state, web atlases, and release ZIPs are Git-ignored. The local release folder contains checksummed showcase, inference-checkpoint, and demo-asset ZIPs. The [dataset audit](benchmarks/dataset_audit.json) lists every frame archive hash. Independent renders on another driver or machine may differ at floating-point precision.

The [final report](FINAL_REPORT.md) includes research references, dataset provenance, methods, measured outcomes, and limitations.
