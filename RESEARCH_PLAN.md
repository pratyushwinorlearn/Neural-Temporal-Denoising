# Research plan

## Question and hypothesis

A low-capacity causal model can improve frame-to-frame stability by blending a denoised current frame with warped reconstructed history. It should reduce history weight at disocclusions, outside the previous camera view, near depth boundaries, and when reflected radiance or illumination changes faster than geometry.

## Phase 1

Use the procedural studio to test simultaneous camera and object motion, the stationary interior to measure stochastic flicker with a fixed scene, and the kinetic mechanism to expose failures on moving glossy surfaces under changing light. Each split holds an entire scene family. The three clips support pipeline validation. Repeat the analytical translation experiment on each new renderer or vector convention before evaluating any motion-aware method.

## Frozen scale allocation

[The 40-sequence manifest](scale_manifest.json) reserves five 24-frame clips per family with 25 train, five validation, and ten test sequences. Studio variants use tabletop objects and turntables. Greenhouse variants use leaves, thin stems, and backlight. Industrial aisles use repeating racks and long camera travel. Kinetic mobiles use hanging assemblies with overlapping motion. Outdoor arcades use large masonry shapes and moving shadow boundaries. Interior variants use room scale and floor-to-wall depth. Mechanisms use specular articulated parts. Night courtyards use pools of artificial light, dark backgrounds, and long foreground occlusions. Each family gets a distinct procedural builder and independent scene parameters. Include stationary controls and lighting-only controls in multiple families.

Keep every builder, its parameter variants, crops, and temporal windows in its assigned split. Freeze each clip's scene parameters and seeds before generating training examples. Pilot interior and mechanism images have been inspected. Exclude those exact clips from future confirmatory summaries and report the unseen night courtyard family separately. Profile new builders before scaling and confirm reference variance with additional independent 256 or 512 spp renders on difficult regions.

## Future controlled experiment

Use the same noisy budgets and input-only guides for a small spatial model, fixed-weight history blending with geometry rejection, and a learned scalar history gate with the same spatial backbone. Warp the previous reconstruction using current-to-previous motion. Compare recurrence with and without visibility cues, and keep the geometry validity masks fixed across evaluation methods. Train using causal windows with state reset at the start, so validation and inference use the same history availability contract.

Report spatial PSNR and SSIM and full-frame and warped temporal residual MAE on the frozen held-out sequences. Stratify results by stationary, moving, lighting-change, and disoccluded pixels. Use an illustrative noninferiority margin of 0.25 dB PSNR and 0.005 SSIM relative to the learned spatial control, to be locked before training. Retain the history gate only if temporal error improves under those spatial criteria. Report per-sequence and per-family values and use sequences as the minimum resampling unit for uncertainty. The number of held-out families limits inference across scene families. Also report latency and peak VRAM on the RTX 4060 and inspect ghosting and specular trails.

## Context

The recurrent Monte Carlo reconstruction paper motivates a causal comparison at low sampling budgets. The Disney work addresses variable-depth compositing bins. This study uses a single RGB image and one primary surface record per pixel with a lightweight history gate. [Chaitanya et al., 2017](https://research.nvidia.com/publication/2017-07_interactive-reconstruction-monte-carlo-image-sequences-using-recurrent), [Zhang et al., 2026](https://studios.disneyresearch.com/2026/07/16/ragged-neighborhood-attention-for-spatiotemporal-neural-denoising-of-deep-monte-carlo-renderings/)

The spatial control is Intel Open Image Denoise with Cycles' low-sample auxiliary passes. [Intel Open Image Denoise](https://github.com/RenderKit/oidn), [Blender render passes](https://docs.blender.org/manual/en/5.1/render/layers/passes.html)
