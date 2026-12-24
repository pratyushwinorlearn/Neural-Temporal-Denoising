# Licensing and research artifacts

The original source code, scripts, configuration, and project documentation are licensed under the [MIT License](LICENSE).

The downloadable checkpoints, sample frames, metrics, and rendered comparisons are original research outputs supplied for inspection and replay. Other redistribution terms for the research artifacts are unspecified. The six neural models were trained from locally initialized parameters on the project's procedural Cycles dataset. OIDN was run locally for comparison. The release contains neither OIDN runtime and model files nor pretrained third-party checkpoints. The scenes use original procedural geometry and materials. The media contains actual renders and silent comparisons, including text rasterized using locally installed fonts. No font files or external scene assets are included.

## Dependencies

Install the dependencies separately using the repository instructions. Their own licenses apply.

| Dependency | License |
| --- | --- |
| Blender/Cycles | [GNU GPL](https://docs.blender.org/manual/en/latest/getting_started/about/license.html) |
| Intel Open Image Denoise 2.4.1 | [Apache-2.0](https://github.com/RenderKit/oidn/blob/v2.4.1/LICENSE.txt) |
| FFmpeg with libx264 | [GPL-enabled build](https://ffmpeg.org/legal.html) |
| PyTorch 2.8.0 | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE), with separate notices for bundled components |
| NumPy, SciPy, scikit-image, OpenEXR | BSD licenses |
| Pillow | MIT-CMU |

The Blender scripts use Blender's Python API. MIT is GPL-compatible. Any distribution of a combined or modified Blender application must satisfy Blender's GPL obligations. This release provides standalone project source without Blender, CUDA, FFmpeg, OIDN, Python wheels, or third-party executables. NVIDIA CUDA components retain their applicable NVIDIA license terms and the installed Python distributions retain their own notices.

The papers cited in the [research report](FINAL_REPORT.md#references-and-software) remain subject to their publishers' terms.
