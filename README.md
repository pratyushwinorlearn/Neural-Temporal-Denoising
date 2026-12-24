# Neural Temporal Denoising

Can a lightweight motion-aware neural denoiser learn when to reuse previously reconstructed frames without sacrificing spatial quality? Phase 1 establishes the data and measurement pipeline for this question. It contains three 24-frame Cycles sequences at 256 × 256, an analytical motion fixture, and raw and spatial OIDN baselines.

![Raw, Blender-bundled OIDN and 128 spp Cycles reference crops](results/comparison_crops.png)

## Run on Windows

The pilot uses Blender 5.1.1 with an RTX 4060 CUDA device, 64-bit CPython 3.13, and FFmpeg/FFprobe on PATH. Blender must have its bundled Open Image Denoise DLL and CPU device library. The default executable path matches the local Blender install. Supply `--blender 'D:\path\to\blender.exe'` for another install.

Run these commands in PowerShell from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Install the pinned CUDA PyTorch wheel for the optional tensor/device check.
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt

.\.venv\Scripts\python.exe phase1.py calibrate
.\.venv\Scripts\python.exe phase1.py profile
.\.venv\Scripts\python.exe phase1.py pilot
.\.venv\Scripts\python.exe phase1.py pilot
.\.venv\Scripts\python.exe phase1.py frame --output pilot/repeat --sequence studio_01 --frame 8
.\.venv\Scripts\python.exe phase1.py evaluate
.\.venv\Scripts\python.exe phase1.py verify
```

The profile renders ten frames and writes its budget before the full pilot. The first `pilot` run completes the remaining frames. The second run records all 72 checkpoint skips for the verifier. Interrupting a render leaves completed frame pairs available for the next invocation. A sidecar SHA-256, frame ID, frozen manifest, and render-code fingerprint determine whether a frame can be reused. Blender logs remain in the selected output directory. The optional PyTorch CUDA wheel is several gigabytes and is independent of rendering and evaluation.

The pilot bundle pairs live under `pilot/frames/`, with verification hashes in [verification.json](results/verification.json). Local numerical render data and logs are Git-ignored. Source, frozen manifests, metrics, figures, and silent MP4s are tracked. Read the [dataset specification](DATASET.md), [research plan](RESEARCH_PLAN.md), and [measured report](Phase1_REPORT.md) for the pipeline contract and results.

## Clips

| Sequence | Split | Preview |
| --- | --- | --- |
| Ceramic studio | Train | [studio_01.mp4](results/studio_01.mp4) |
| Terracotta interior | Validation | [interior_01.mp4](results/interior_01.mp4) |
| Kinetic mechanism | Test | [mechanism_01.mp4](results/mechanism_01.mp4) |
