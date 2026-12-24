# Pilot dataset

The [pilot manifest](pilot_manifest.json) fixes three procedural scene families, frame IDs 0001–0024, 256 × 256, 24 fps, split membership, ten profile frames, and three independent 256 spp checks. Geometry, assets, lighting, and camera animation are authored in [scenes.py](scenes.py). Build or modify a scene family before deriving any temporal windows or crops. The separate [scale allocation](scale_manifest.json) reserves 40 sequence IDs across eight families.

## Storage

Each `pilot/frames/<sequence_id>/<frame_id>.npz` is losslessly ZIP-compressed. Its same-stem JSON sidecar is the commit record. It carries frame, sequence, split and scene family IDs, Blender projection and camera-to-world transforms, rigid object transforms, light power, render settings, per-role seeds, alignment checks, wall timings, and archive SHA-256. Numeric arrays are channels-last with a top-left origin. A missing or corrupt archive, sidecar, or fingerprint is rendered again. A file lock excludes simultaneous Blender writers for a given output root.

| Array | Shape and type | Meaning |
| --- | --- | --- |
| `rgb_1`, `rgb_2`, `rgb_4` | H × W × 3 float32 | Raw scene-linear Rec.709 Cycles beauty, with a distinct fixed seed per frame and sampling budget |
| `rgb_128`, selected `rgb_256` | H × W × 3 float32 | Independently seeded reference renders with Cycles denoising and adaptive sampling disabled |
| `oidn_1`, `oidn_2`, `oidn_4` | H × W × 3 float32 | Offline spatial baseline using the Blender-bundled OIDN CPU RT filter in HDR mode with same-render Cycles denoising albedo and normal and `cleanAux=false` |
| `depth` | H × W float32 | Current pixel-center first-hit camera-axis depth in Blender units. Invalid entries are zero and explicitly masked |
| `normal`, `albedo` | H × W × 3 float16 | First-hit world-space geometric face normal and material base color in linear Rec.709. Both are zero where invalid |
| `valid`, `object_id` | H × W bool, uint16 | Current first-hit geometry mask and sequence-local surface object ID. ID 0 marks the world background |
| `backward_flow` | H × W × 2 float32 | Current-to-previous displacement in pixels. Add it to current coordinates to sample history. Positive x points right and positive y points down |
| `previous_depth` | H × W float32 | Previous-camera depth of the reprojected surface point, used for evaluation footprint checks |
| `history_in_bounds`, `history_visible` | H × W bool | Previous projection inside the camera frustum and same point first visible along the previous ray |
| `cycles_vector_4` | H × W × 4 float32 | Raw 4 spp Cycles Vector pass for validation. Its native first pair is previous minus current with y up. Its second pair is current minus next with y up |

Current guides come from Blender scene ray casts through pixel centers, independent of the Monte Carlo samples. The previous position uses the same rigid surface point transformed into the prior camera. An independent prior visibility ray checks object identity and hit-point distance within `max(0.0005, 0.0001 × ray distance)` Blender units. Frame 1 has empty history. Reprojection diagnostics further reject mismatched objects or depth in the bilinear footprint. The estimator can still see changing reflected radiance and illumination on a geometrically visible surface. The mesh guide contract covers the pilot's opaque surfaces, static topology, and rigid motion.

Cycles samples the pixel footprint with jitter. At silhouettes or depth discontinuities the raw beauty can mix surfaces while a pixel-center guide identifies one surface. Independent sampled object IDs and depth are compared against stable pixel-center interiors for every render role. The native background depth sentinel is invalid and is recorded in the audit. Native reference guides are discarded after the alignment check.

## Loader

```python
from data import PilotDataset

dataset = PilotDataset("pilot", split="train", spp=2, window=3)
example = dataset[0]
rgb = example["inputs"]["rgb"]     # T × H × W × 3
target = example["target"]         # T × H × W × 3
```

The loader verifies the archive checksum and frame and sequence IDs on read. Split selection precedes window construction. The first frame in each window has zeroed history inputs. `inputs` contains only the chosen noisy RGB budget and causal geometric features from the current and preceding frames. The target is a separate field. The baseline, 256 spp checks, object identity diagnostics, and native future vector components are excluded from model inputs. NumPy arrays work with PyTorch's default batch collation. For spatial transforms, apply the same crop and transform to the target and every input frame and vector, then recompute history availability relative to the crop.

Exposure is zero stops for the scene-linear EXRs. The fixed display transform for every preview and metric clamps negative values to zero, applies `x/(1+x)`, then the sRGB transfer function. It has no scene-specific or target-derived statistics. The world background contributes RGB and remains part of full-frame spatial scores.
