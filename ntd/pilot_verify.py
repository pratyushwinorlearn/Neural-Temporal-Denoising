"""End-to-end sanity checks against written pilot data and a fresh rerender."""

import json
import re
import shutil
import subprocess

import numpy as np

from ntd.pilot_data import FEATURES, MANIFEST, MANIFEST_PATH, ROOT, SPP, PilotDataset, atomic_json, digest, read_frame, seed


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def verify(output, repeat, results):
    results.mkdir(parents=True, exist_ok=True)
    width, height = MANIFEST['resolution']
    hw = (height, width)
    start, end = MANIFEST['frames']
    scale = json.loads((ROOT / 'configs/pilot_scale_manifest.json').read_text(encoding='utf-8'))
    allocation = {}
    for family in scale['families']:
        for item in family['sequences']:
            check(item not in allocation, f'Duplicate plan sequence: {item}')
            allocation[item] = (family['id'], family['split'])
    check(len(allocation) == 40 and len({f['id'] for f in scale['families']}) == 8, 'Scale manifest counts')
    check({s['split'] for s in MANIFEST['sequences']} == {'train', 'validation', 'test'}, 'Pilot split coverage')
    check(len({s['family'] for s in MANIFEST['sequences']}) == 3, 'Pilot family overlap')
    seeds, inventory, native_motion_errors, videos = set(), [], [], []
    min_agreement, max_p95, max_static_flow = 1.0, 0.0, 0.0
    native_invalid_depth = 0
    mask_counts = {'invalid_primary': 0, 'disoccluded_in_view': 0, 'out_of_view': 0,
                   'visible_history': 0, 'depth_object_edges': 0}
    run_ids = set()
    for spec in MANIFEST['sequences']:
        seq = spec['id']
        check((spec['family'], spec['split']) == allocation[seq], f'Frozen scale mapping: {seq}')
        dataset = PilotDataset(output, spec['split'], 2, window=3)
        check(len(dataset) == 22, f'Causal window count: {seq}')
        for i in (0, -1):
            example = dataset[i]
            check(example['sequence_id'] == seq, f'Window crossed a split: {seq}')
            check(np.all(np.diff(example['frame_ids']) == 1), f'Window IDs: {seq}')
            check(set(example['inputs']) == set(FEATURES) | {'rgb'}, f'Input allowlist: {seq}')
            check(not example['inputs']['history_visible'][0].any(), 'First window frame has history')
            check(example['target'].shape == (3, *hw, 3), 'Window target shape')
            last, _ = read_frame(output, seq, int(example['frame_ids'][-1]))
            np.testing.assert_array_equal(example['target'][-1], last['rgb_128'])
            np.testing.assert_array_equal(example['inputs']['rgb'][-1], last['rgb_2'])
        for frame in range(start, end + 1):
            a, m = read_frame(output, seq, frame)
            run_ids.add(m['run_id'])
            expected_spp = {1, 2, 4, 128} | ({256} if frame in spec['convergence'] else set())
            shapes = {f'rgb_{spp}': (*hw, 3) for spp in expected_spp}
            shapes.update({f'oidn_{spp}': (*hw, 3) for spp in SPP})
            shapes.update({k: hw for k in ('valid', 'history_visible', 'history_in_bounds', 'object_id',
                                           'depth', 'previous_depth')})
            shapes.update(normal=(*hw, 3), albedo=(*hw, 3), backward_flow=(*hw, 2), cycles_vector_4=(*hw, 4))
            check(set(a) == set(shapes), f'Array keys: {seq}/{frame}')
            for key, shape in shapes.items():
                check(a[key].shape == shape and np.isfinite(a[key]).all(), f'Shape or finiteness: {seq}/{frame}/{key}')
            check(m['family'] == spec['family'] and m['split'] == spec['split'], 'Frame split metadata')
            for key in ('camera_to_world', 'projection'):
                check(np.asarray(m[key]).shape == (4, 4) and np.isfinite(m[key]).all(), key)
            check(set(map(int, m['renders'])) == expected_spp, f'Render roles: {seq}/{frame}')
            enabled = [d for d in m['settings']['devices'] if d['enabled']]
            check(len(enabled) == 1 and enabled[0]['type'] == 'CUDA' and 'RTX 4060' in enabled[0]['name'], 'GPU')
            check(not m['settings']['cycles_denoising'] and not m['settings']['adaptive_sampling'], 'Cycles settings')
            for spp in expected_spp:
                record = m['renders'][str(spp)]
                value = record['seed']
                check(value == seed(seq, frame, spp) and value not in seeds, 'Seed reproducibility or collision')
                check(record['frame_id'] == frame and record['samples'] == spp, 'Render frame ID or SPP')
                check(record['stable_object_agreement'] >= .97 and record['stable_depth_abs_p95'] <= .065,
                      'Render guides failed alignment')
                min_agreement = min(min_agreement, record['stable_object_agreement'])
                max_p95 = max(max_p95, record['stable_depth_abs_p95'])
                native_invalid_depth += record['native_invalid_depth_pixels']
                seeds.add(value)
            valid = a['valid']
            check(valid.dtype == bool and a['history_visible'].dtype == bool and a['history_in_bounds'].dtype == bool,
                  'Mask dtype')
            check(np.array_equal(a['object_id'] != 0, valid), 'Object background mask')
            check((a['depth'][valid] > 0).all() and not a['depth'][~valid].any(), 'Depth sentinel')
            check(not a['normal'][~valid].any() and not a['albedo'][~valid].any(), 'Background guides')
            check(np.max(abs(np.linalg.norm(a['normal'][valid].astype(np.float32), axis=1) - 1)) < .002,
                  'Nonunit geometry normals')
            check(not (a['history_visible'] & ~a['history_in_bounds']).any(), 'Visibility outside view')
            check(not (a['history_in_bounds'] & ~valid).any(), 'History on background')
            check((a['previous_depth'][a['history_in_bounds']] > 0).all(), 'Invalid projected prior depth')
            edge = (a['object_id'][1:] != a['object_id'][:-1]) & (abs(a['depth'][1:] - a['depth'][:-1]) > .15)
            mask_counts['depth_object_edges'] += int(edge.sum())
            mask_counts['invalid_primary'] += int((~valid).sum())
            if frame == start:
                check(not a['history_in_bounds'].any() and not a['backward_flow'].any(), 'First-frame history')
            else:
                mask_counts['disoccluded_in_view'] += int((a['history_in_bounds'] & ~a['history_visible']).sum())
                mask_counts['out_of_view'] += int((valid & ~a['history_in_bounds']).sum())
                mask_counts['visible_history'] += int(a['history_visible'].sum())
                if spec['condition'] == 'stationary-control':
                    max_static_flow = max(max_static_flow, float(abs(a['backward_flow']).max()))
                # Restrict the comparison to locally coherent moving interiors; Cycles rays are jittered.
                flow = a['backward_flow']
                interior = a['history_visible'] & (np.linalg.norm(flow, axis=2) >= .5)
                for axis in (0, 1):
                    for step in (-1, 1):
                        interior &= ((a['object_id'] == np.roll(a['object_id'], step, axis))
                                     & (np.linalg.norm(flow - np.roll(flow, step, axis), axis=2) < .1))
                native = a['cycles_vector_4'][..., :2] * (1, -1)
                native_motion_errors.extend(np.linalg.norm(native[interior] - flow[interior], axis=1).tolist())
            inventory.append({'sequence': seq, 'frame': frame, 'sha256': m['sha256']})
        ffprobe = shutil.which('ffprobe')
        streams = json.loads(subprocess.check_output([
            ffprobe, '-v', 'error', '-show_entries', 'stream=codec_type,nb_frames,r_frame_rate',
            '-of', 'json', str(results / f'{seq}.mp4'),
        ], text=True))['streams']
        check(streams == [{'codec_type': 'video', 'r_frame_rate': '24/1', 'nb_frames': '24'}], f'Silent video: {seq}')
        videos.append({'sequence': seq, **streams[0]})
    check(len(run_ids) == 1, 'Mixed renderer versions in pilot')
    check(all(mask_counts.values()), 'Pilot did not exercise background, occlusion and depth boundaries')
    check(max_static_flow < .001, f'Static flow: {max_static_flow}')
    motion_p50, motion_p95 = np.quantile(native_motion_errors, [.5, .95]).tolist()
    check(motion_p50 < .15 and motion_p95 < .5, f'Native/analytic pilot motion discrepancy: {motion_p50}, {motion_p95}')
    reference, before = read_frame(output, 'studio_01', 8)
    rerendered, after = read_frame(repeat, 'studio_01', 8)
    for key in ('camera_to_world', 'projection', 'transforms', 'light_power', 'settings', 'run_id'):
        check(before[key] == after[key], f'Repeat metadata: {key}')
    max_diffs = {}
    for key, value in reference.items():
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(value, rerendered[key], atol=3e-5, rtol=1e-4, err_msg=f'Repeat {key}')
            max_diffs[key] = float(np.max(abs(value.astype(np.float64) - rerendered[key])))
        else:
            np.testing.assert_array_equal(value, rerendered[key])
    calibration = json.loads((output / 'calibration.json').read_text(encoding='utf-8'))
    for key in ('backward_xy_down', 'cycles_xyzw'):
        np.testing.assert_allclose(calibration[f'measured_{key}'], calibration[f'expected_{key}'], atol=.002)
    check(not calibration['uncovered_background_history_visible'], 'Analytic disocclusion')
    debug = (output / 'calibrate.log').read_text(encoding='utf-8', errors='replace')
    gpu_proof = re.search(r'Path tracing on: NVIDIA GeForce RTX 4060 Laptop GPU \(CUDA\).*', debug)
    check(gpu_proof, 'Cycles CUDA device absent in path-tracing log')
    resume = (output / 'pilot.log').read_text(encoding='utf-8', errors='replace')
    skipped = set(re.findall(r'VERIFIED SKIP (\w+)/(\d+)', resume))
    expected = {(item['sequence'], f"{item['frame']:04d}") for item in inventory}
    check(skipped == expected and 'COMMITTED ' not in resume, 'Rerun pilot after rendering to verify all 72 skips')
    atomic_json(results / 'verification.json', {
        'manifest_sha256': digest(MANIFEST_PATH), 'scale_manifest_sha256': digest(ROOT / 'configs/pilot_scale_manifest.json'),
        'pilot_bundles': inventory, 'unique_seeds': len(seeds), 'verified_resume_skips': len(skipped),
        'spatial_alignment_min_stable_object_agreement': min_agreement,
        'spatial_alignment_max_stable_depth_p95_scene_units': max_p95,
        'motion_native_vs_center_pixels': {'pairs': len(native_motion_errors), 'p50': motion_p50, 'p95': motion_p95},
        'stationary_max_absolute_flow_pixels': max_static_flow,
        'invalid_native_depth_count_across_render_roles': native_invalid_depth, 'masks': mask_counts,
        'same_seed_clean_process_repeat_max_abs': max_diffs, 'cycles_debug_evidence': gpu_proof.group(0),
        'video_probes': videos, 'sanity_checks': 'passed',
    })
    print(f"Verified {len(inventory)} bundles, {len(seeds)} unique seeds, all split/loader checks and resume skips")
