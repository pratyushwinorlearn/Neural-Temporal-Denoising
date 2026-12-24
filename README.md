# Neural Temporal Denoising

We rendered 960 Cycles frames to test whether a 2.50M-parameter gated U-Net can use earlier frames to reduce flicker. At 2 samples per pixel (spp), it cut warped temporal error by **54.0% and 57.1%** against a matched framewise U-Net across two seeds. Entire scene families were held out for testing.

Fixed blending with **OIDN 2.4.1** won on spatial PSNR at every sample budget. The gated model took less time per frame on the test machine and gave up spatial quality. At 4 spp, the second-seed gated model also scored **0.41 dB below its framewise control**.

OIDN ran on the CPU, with a separate visibility-gated blend as the temporal baseline. The timings measure the original hardware and settings at their respective quality levels.

| Method at 2 spp | PSNR | Warped temporal MAE | Render + reconstruction |
| --- | ---: | ---: | ---: |
| Gated U-Net | 28.05 dB | 0.00840 | 41.66 ms/frame |
| OIDN 2.4.1 | 32.68 dB | 0.01420 | 78.85 ms/frame |
| Fixed OIDN blend | 33.50 dB | 0.00970 | 78.95 ms/frame |

[Final report](FINAL_REPORT.md) · [Held-out metrics](benchmarks/test_summary.json) · [Training and metric audit](benchmarks/release_audit.json) · [Dataset manifest](configs/dataset_manifest.json)

## Demo

Watch the [12-second silent comparison](docs/media/ntd_showcase.mp4) or inspect the [test-clip crops](docs/figures/heldout_crops.png). To use the local split viewer on Windows, extract `ntd-demo-assets.zip` into the repository root and double-click [Launch Demo.cmd](<Launch Demo.cmd>).

| OIDN and gated U-Net | Learned history weight |
| --- | --- |
| ![Paused comparison of OIDN and the gated U-Net](docs/figures/demo_comparison.jpg) | ![History gate on a held-out night courtyard clip](docs/figures/demo_gate.jpg) |

## Replay the frozen checkpoint on Windows

You need CPython 3.13 and an NVIDIA GPU with CUDA and bfloat16 support. The benchmark used an RTX 4060 Laptop GPU. Download `ntd-checkpoints.zip`, `ntd-replay-sample.zip`, and `SHA256SUMS.txt` from the [v1.0.0 release](https://github.com/pratyushwinorlearn/Neural-Temporal-Denoising/releases/tag/v1.0.0) and put them in `artifacts/release/`. Run this from the checkout in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-cuda.txt
$release = 'artifacts/release'
$checksums = Get-Content "$release/SHA256SUMS.txt"
foreach ($asset in 'ntd-checkpoints.zip', 'ntd-replay-sample.zip') {
    $hash = (Get-FileHash -LiteralPath "$release/$asset").Hash.ToLowerInvariant()
    if ("$hash  $asset" -notin $checksums) { throw "Checksum mismatch for $asset" }
    Expand-Archive -LiteralPath "$release/$asset" -DestinationPath . -Force
}
.\.venv\Scripts\python.exe -m ntd.packing --sequence outdoor_arcade_02
.\.venv\Scripts\python.exe -m ntd.replay --output artifacts/replay.json
```

The checkpoint ZIP includes the six selected inference weights and their validation records. The replay ZIP contains one 24-frame test clip and the locked dataset index. Replay compares that clip with the saved per-frame PSNR and writes its check to `artifacts/replay.json`. For the full render and benchmark commands, see the [reproduction section](FINAL_REPORT.md#reproducibility-and-phase-1-provenance).

To repeat the training audit, verify and extract `ntd-training-state.zip` as well, then run `.\.venv\Scripts\python.exe -m ntd.release_audit`. It checks the saved AdamW counters and recomputes the headline metrics from CSV.

The [release manifest](benchmarks/release_assets.json) lists the ZIP sizes and SHA-256 checksums. The full dataset is generated locally and its hashes are recorded in the [dataset audit](benchmarks/dataset_audit.json). Raw frames, weights, optimizer state, and release ZIPs stay outside Git.

## License

Original project software is licensed under [MIT](LICENSE). The [licensing notice](NOTICE.md) explains the scope of the license, the research artifacts, and the separately installed dependencies.
