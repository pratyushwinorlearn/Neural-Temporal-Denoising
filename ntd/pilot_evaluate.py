"""Fixed-display metrics, profiles and real render previews."""

import csv
import json
import platform
import statistics
import subprocess
import sys
from collections import defaultdict

import numpy as np
from skimage.metrics import structural_similarity

from ntd.pilot_data import MANIFEST, ROOT, SPP, atomic_json, frame_path, read_frame
from ntd.pilot_cli import profile
from ntd.previews import calibration_figure, comparison, display, image, reprojection, video


def history_grid(a, previous):
    h, w = a['valid'].shape
    y, x = np.indices((h, w))
    u = x + a['backward_flow'][..., 0]
    v = y + a['backward_flow'][..., 1]
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - x0, v - y0
    xs = np.stack((x0, x0 + 1, x0, x0 + 1))
    ys = np.stack((y0, y0, y0 + 1, y0 + 1))
    weights = np.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy)).astype(np.float32)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    depths = a['previous_depth']
    safe_depth = abs(previous['depth'][ys, xs] - depths) <= .06 + .01 * depths
    same_object = previous['object_id'][ys, xs] == a['object_id']
    usable = a['history_visible'] & np.all((weights <= 1e-4) | (inside & safe_depth & same_object), axis=0)
    return (ys, xs, weights), usable


def warp(rgb, grid):
    ys, xs, weights = grid
    return (weights[..., None] * rgb[ys, xs]).sum(axis=0)


def spatial(prediction, reference):
    mse = float(np.mean((prediction - reference) ** 2, dtype=np.float64))
    return {
        'psnr_db': -10 * np.log10(mse) if mse else None,
        'ssim': float(structural_similarity(reference, prediction, channel_axis=2, data_range=1.0,
                                            gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
    }


def mae(array, mask=None):
    if mask is not None:
        if not mask.any():
            return None
        array = array[mask]
    return float(np.mean(abs(array), dtype=np.float64))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['sequence'], row['method'], row['spp'])].append(row)
    keys = ('psnr_db', 'ssim', 'temporal_mae', 'warped_temporal_mae', 'disoccluded_mae',
            'render_seconds', 'oidn_seconds')
    return [
        {'sequence': seq, 'method': method, 'spp': spp,
         **{key: statistics.mean(values) if (values := [r[key] for r in entries if r[key] is not None])
            else None for key in keys}}
        for (seq, method, spp), entries in groups.items()
    ]


def command(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding='utf-8', errors='replace').strip()


def hardware(settings, output):
    import PIL
    import skimage
    import scipy

    system = json.loads(command([
        'powershell.exe', '-NoProfile', '-Command',
        "$o=Get-CimInstance Win32_OperatingSystem; $c=Get-CimInstance Win32_Processor; "
        "@{os=$o.Caption; build=$o.BuildNumber; cpu=$c.Name; "
        "ram_gib=[math]::Round($o.TotalVisibleMemorySize/1MB,2)}|ConvertTo-Json -Compress",
    ]))
    nvidia = command(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                      '--format=csv,noheader,nounits']).splitlines()
    nvidia_header = command(['nvidia-smi']).splitlines()[2].strip()
    torch_probe = ('import importlib.util, json, sys\n'
                   'if importlib.util.find_spec("torch") is None:\n'
                   '    print(json.dumps({"installed": False})); sys.exit(0)\n'
                   'import torch\n'
                   'from data import PilotDataset\n'
                   'ok = torch.cuda.is_available()\n'
                   'loader = torch.utils.data.DataLoader(PilotDataset(sys.argv[1], "train", 2, window=2))\n'
                   'batch = next(iter(loader))["inputs"]["rgb"]\n'
                   'print(json.dumps(dict(torch=torch.__version__, compiled_cuda=torch.version.cuda, '
                   'cuda_available=ok, cuda_device=torch.cuda.get_device_name(0) if ok else None, '
                   'loader_batch_shape=list(batch.to("cuda").shape) if ok else list(batch.shape), '
                   'cuda_tensor=(torch.arange(3,device="cuda")**2).tolist() if ok else None)))')
    try:
        torch_result = json.loads(command([sys.executable, '-c', torch_probe, str(output)]))
    except subprocess.CalledProcessError as error:
        torch_result = {'probe_failed': str(error)}
    return {
        **system, 'gpu_name_driver_vram_mib': nvidia, 'nvidia_smi_header': nvidia_header,
        'host_python': platform.python_version(), 'numpy': np.__version__, 'pillow': PIL.__version__,
        'scikit_image': skimage.__version__, 'scipy': scipy.__version__,
        'ffmpeg': command(['ffmpeg', '-version']).splitlines()[0],
        'pytorch': torch_result, 'render_settings': settings,
    }


def evaluate(output, results):
    results.mkdir(parents=True, exist_ok=True)
    rows, convergence, motion, cases, reference_times = [], [], [], [], []
    first, last = MANIFEST['frames']
    bytes_total, wall_total = 0, 0.0
    for spec in MANIFEST['sequences']:
        sequence_id = spec['id']
        previous, last_images = None, None
        for frame in range(first, last + 1):
            a, meta = read_frame(output, sequence_id, frame)
            path = frame_path(output, sequence_id, frame)
            bytes_total += path.stat().st_size + path.with_suffix('.json').stat().st_size
            wall_total += meta['wall_seconds']
            reference_times.append(meta['renders']['128']['render_seconds_including_exr_write'])
            images = {key: display(value) for key, value in a.items() if key.startswith(('rgb_', 'oidn_'))}
            ref = images['rgb_128']
            if 'rgb_256' in images:
                convergence.append({
                    'sequence': sequence_id, 'frame': frame, **spatial(ref, images['rgb_256']),
                    'display_mae': mae(ref - images['rgb_256']),
                    'linear_mae': mae(a['rgb_128'] - a['rgb_256']),
                    'render_128_seconds': meta['renders']['128']['render_seconds_including_exr_write'],
                    'render_256_seconds': meta['renders']['256']['render_seconds_including_exr_write'],
                })
            if previous is not None:
                grid, usable = history_grid(a, previous)
                disoccluded = a['history_in_bounds'] & ~a['history_visible']
                current_motion = np.linalg.norm(a['backward_flow'], axis=2)
                moving = usable & (current_motion >= .5)
                error_warps = abs(ref - warp(last_images['rgb_128'], grid))
                motion.append({
                    'sequence': sequence_id, 'frame': frame,
                    'valid_pixels': int(a['valid'].sum()), 'visible_history_pixels': int(a['history_visible'].sum()),
                    'out_of_history_view_pixels': int((a['valid'] & ~a['history_in_bounds']).sum()),
                    'disoccluded_pixels': int(disoccluded.sum()), 'usable_bilinear_pixels': int(usable.sum()),
                    'moving_usable_pixels': int(moving.sum()), 'moving_warped_display_mae': mae(error_warps, moving),
                    'moving_unwarped_display_mae': mae(ref - last_images['rgb_128'], moving),
                })
                if frame == spec['preview']:
                    reprojection(spec, a, previous, warp(previous['rgb_128'], grid), usable,
                                 results / f'{sequence_id}_reprojection.png')
            if frame == spec['preview']:
                cases.append((spec, a))
                image(ref).save(results / f'{sequence_id}_reference.png')
            for spp in SPP:
                record = meta['renders'][str(spp)]
                for method, key in (('raw', f'rgb_{spp}'), ('oidn', f'oidn_{spp}')):
                    img = images[key]
                    delta = img - ref
                    temporal = warped_temporal = disoccluded_mae = None
                    if last_images is not None:
                        last_delta = last_images[key] - last_images['rgb_128']
                        temporal = mae(delta - last_delta)
                        warped_temporal = mae(delta - warp(last_delta, grid), usable)
                        disoccluded_mae = mae(delta, disoccluded)
                    rows.append({
                        'sequence': sequence_id, 'split': spec['split'], 'frame': frame,
                        'spp': spp, 'method': method, **spatial(img, ref),
                        'temporal_mae': temporal, 'warped_temporal_mae': warped_temporal,
                        'disoccluded_mae': disoccluded_mae,
                        'render_seconds': record['render_seconds_including_exr_write'],
                        'oidn_seconds': record['oidn_seconds'] if method == 'oidn' else None,
                    })
            previous, last_images = a, images
        video(spec, ((frame, read_frame(output, sequence_id, frame)[0]) for frame in range(first, last + 1)),
              results / f'{sequence_id}.mp4', MANIFEST['fps'])
    comparison(cases, results / 'comparison_crops.png')
    calibration_figure(output / 'calibration.npz', results / 'calibration.png')
    with (results / 'frame_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(results / 'motion.json', motion)
    atomic_json(results / 'hardware.json', hardware(meta['settings'], output))
    atomic_json(results / 'calibration.json', json.loads((output / 'calibration.json').read_text(encoding='utf-8')))
    atomic_json(results / 'profile.json', profile(output))
    atomic_json(results / 'metrics.json', {
        'dataset': MANIFEST['dataset'], 'frame_count': last * len(MANIFEST['sequences']),
        'display_transform': 'max(x, 0), then x/(1+x), then the IEC sRGB OETF; float metrics in [0,1]',
        'temporal_error': 'mean(abs((estimate_t - ref_t) - (estimate_prev - ref_prev))) in display RGB',
        'warped_temporal_error': 'same error with previous residual bilinearly warped on safe history pixels',
        'pilot_frame_bundles_bytes': bytes_total, 'pilot_wall_seconds_sum': wall_total,
        'mean_render_128_seconds': statistics.mean(reference_times),
        'by_sequence': summarize(rows), 'convergence_128_vs_256': convergence,
    })
    print(f'Wrote {len(rows)} method/frame records and three silent previews to {results}')
