"""Blender 5.1 background worker. Use python -m ntd.pilot_cli to launch the pilot."""

import argparse
import json
import msvcrt
import platform
import sys
from pathlib import Path
from time import perf_counter

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / '.venv/Lib/site-packages'))
import numpy as np
import OpenEXR

from ntd.pilot_data import MANIFEST, MANIFEST_PATH, SPP, atomic_json, checked_metadata, digest, frame_path, seed
from ntd.geometry import raster
from ntd.oidn import OIDN
from ntd.pilot_scenes import BUILDERS


def setup(family, width, height):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == 'CUDA' and 'RTX 4060' in device.name
    devices = [{'name': d.name, 'type': d.type, 'enabled': d.use} for d in prefs.devices]
    if sum(d['enabled'] for d in devices) != 1:
        raise RuntimeError(f'Required a single RTX 4060 CUDA device: {devices}')
    s.cycles.device = 'GPU'
    s.cycles.use_denoising = s.cycles.use_adaptive_sampling = s.cycles.use_animated_seed = False
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces = 6, 4, 4
    s.cycles.sample_clamp_direct = s.cycles.sample_clamp_indirect = 0
    r = s.render
    r.threads_mode, r.threads = 'FIXED', 6
    r.use_motion_blur = r.use_compositing = r.use_sequencer = False
    r.use_persistent_data = True
    r.film_transparent = False
    r.resolution_x, r.resolution_y = width, height
    r.resolution_percentage, r.fps = 100, MANIFEST['fps']
    r.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    r.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    r.image_settings.color_depth = '32'
    r.image_settings.use_exr_interleave = True
    r.image_settings.exr_codec = 'ZIP'
    s.view_settings.view_transform = 'Standard'
    s.view_settings.exposure, s.view_settings.gamma = 0, 1
    s.frame_start, s.frame_end = MANIFEST['frames']
    layer = s.view_layers[0]
    layer.use_pass_vector = layer.use_pass_z = layer.use_pass_normal = layer.use_pass_object_index = True
    layer.cycles.denoising_store_passes = True
    world = bpy.data.worlds.new('Neutral room ambient')
    world.use_nodes = True
    world.node_tree.nodes.get('Background').inputs['Color'].default_value = (.18, .22, .30, 1)
    world.node_tree.nodes.get('Background').inputs['Strength'].default_value = .32
    s.world = world
    BUILDERS[family](s)
    meshes = sorted((obj for obj in s.objects if obj.type == 'MESH'), key=lambda obj: obj.name)
    for index, obj in enumerate(meshes, 1):
        obj.pass_index = index
    s.frame_set(s.frame_start)
    return s, devices


def render(scene, path, spp, random_seed):
    scene.cycles.samples, scene.cycles.seed = spp, random_seed
    scene.render.filepath = str(path)
    start = perf_counter()
    if bpy.ops.render.render(write_still=True) != {'FINISHED'}:
        raise RuntimeError('Cycles render did not finish')
    seconds = perf_counter() - start
    with OpenEXR.File(str(path), separate_channels=True) as exr:
        ch = exr.channels()

        def read(pass_name, axis):
            parts = [ch[f'ViewLayer.{pass_name}.{letter}'].pixels for letter in axis]
            return np.stack(parts, axis=-1) if len(parts) > 1 else parts[0].copy()

        arrays = {'rgb': read('Combined', 'RGB'), 'depth': read('Depth', 'Z'),
                  'index': read('Object Index', 'X'), 'vector': read('Vector', 'XYZW'),
                  'normal': read('Denoising Normal', 'XYZ'), 'albedo': read('Denoising Albedo', 'RGB')}
    path.unlink()
    return arrays, seconds


def state(scene):
    graph = bpy.context.evaluated_depsgraph_get()
    return {
        'frame_id': scene.frame_current,
        'transforms': {obj.name: [list(row) for row in obj.evaluated_get(graph).matrix_world]
                       for obj in scene.objects},
        'light_power': {obj.name: obj.evaluated_get(graph).data.energy
                        for obj in scene.objects if obj.type == 'LIGHT'},
        'camera_intrinsics': {name: getattr(scene.camera.data, name)
                              for name in ('lens', 'sensor_width', 'shift_x', 'shift_y', 'clip_start', 'clip_end')},
    }


def stable_region(features):
    index, depth = features['object_id'], features['depth']
    good = features['valid'].copy()
    for axis in (0, 1):
        for shift in (-1, 1):
            good &= (index == np.roll(index, shift, axis)) & (abs(depth - np.roll(depth, shift, axis)) < .08)
    good[[0, -1], :] = good[:, [0, -1]] = False
    return good


def save_frame(scene, output, spec, frame, run_id, oidn, settings):
    sequence_id = spec['id']
    path = frame_path(output, sequence_id, frame)
    try:
        checked_metadata(path, sequence_id, frame, run_id)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    else:
        print(f'VERIFIED SKIP {sequence_id}/{frame:04d}', flush=True)
        return
    start = perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, camera = raster(scene, frame, *MANIFEST['resolution'])
    geometry_seconds = perf_counter() - start
    expected = state(scene)
    stable = stable_region(arrays)
    runs = {}
    levels = list(MANIFEST['samples'])
    if frame in spec['convergence']:
        levels.append(MANIFEST['convergence_samples'])
    for spp in levels:
        value = seed(sequence_id, frame, spp)
        native, seconds = render(scene, output / 'render.exr', spp, value)
        if state(scene) != expected:
            raise RuntimeError(f'Scene changed across render roles for {sequence_id}/{frame}/{spp}')
        arrays[f'rgb_{spp}'] = native['rgb']
        valid_depth = np.isfinite(native['depth']) & (native['depth'] > 0) & (native['depth'] < 1e8)
        same = (native['index'] == arrays['object_id']) & stable
        agreement = float(same.sum() / stable.sum())
        depth_p95 = float(np.quantile(abs(native['depth'][same] - arrays['depth'][same]), .95))
        if agreement < .97 or depth_p95 > .065:
            raise ValueError(f'Spatial alignment failed {sequence_id}/{frame}/{spp}: {agreement=}, {depth_p95=}')
        record = {'frame_id': scene.frame_current, 'seed': value, 'samples': spp,
                  'render_seconds_including_exr_write': seconds,
                  'native_invalid_depth_pixels': int((~valid_depth).sum()),
                  'stable_object_agreement': agreement, 'stable_depth_abs_p95': depth_p95}
        if spp in SPP:
            arrays[f'oidn_{spp}'], record['oidn_seconds'] = oidn.denoise(
                native['rgb'], native['albedo'], native['normal'],
            )
        if spp == 4:
            arrays['cycles_vector_4'] = native['vector']
        runs[str(spp)] = record
    for name, a in arrays.items():
        if not np.isfinite(a).all():
            raise ValueError(f'Invalid array {name} for {sequence_id}/{frame}')
    pending = path.with_suffix('.pending')
    with pending.open('wb') as file:
        np.savez_compressed(file, **arrays)
    pending.replace(path)
    atomic_json(path.with_suffix('.json'), {
        'dataset': MANIFEST['dataset'], 'manifest_sha256': digest(MANIFEST_PATH), 'run_id': run_id,
        'sequence_id': sequence_id, 'family': spec['family'], 'split': spec['split'],
        **expected, **camera, 'settings': settings, 'renders': runs,
        'geometry_seconds': geometry_seconds, 'sha256': digest(path),
        'wall_seconds': perf_counter() - start,
    })
    print(f'COMMITTED {sequence_id}/{frame:04d} {perf_counter() - start:.2f}s', flush=True)


def calibration(output):
    s, devices = setup('fixture', 64, 64)
    features, _ = raster(s, 2, 64, 64)
    native, seconds = render(s, output / 'render.exr', 4, 42)
    repeat, _ = render(s, output / 'render.exr', 4, 42)
    core = np.s_[27:37, 27:37]
    np.testing.assert_allclose(features['backward_flow'][core], np.broadcast_to((-8, 4), (10, 10, 2)), atol=.002)
    np.testing.assert_allclose(native['vector'][core], np.broadcast_to((-8, -4, -4, 8), (10, 10, 4)), atol=.002)
    np.testing.assert_allclose(repeat['rgb'], native['rgb'], rtol=1e-5, atol=1e-6)
    assert features['history_visible'][core].all()
    assert not features['history_visible'][37, 20] and features['history_in_bounds'][37, 20]
    assert not features['valid'][0, 0] and features['depth'][0, 0] == 0 and native['depth'][0, 0] >= 1e8
    s.frame_set(1)
    prev, _ = render(s, output / 'render.exr', 4, 43)
    np.savez_compressed(output / 'calibration.npz', **features, rgb=native['rgb'], previous_rgb=prev['rgb'])
    atomic_json(output / 'calibration.json', {
        'devices': devices, 'render_seconds': seconds, 'current_frame': 2,
        'pixels_per_unit': 16, 'expected_backward_xy_down': [-8, 4],
        'measured_backward_xy_down': features['backward_flow'][32, 32].tolist(),
        'expected_cycles_xyzw': [-8, -4, -4, 8], 'measured_cycles_xyzw': native['vector'][32, 32].tolist(),
        'same_seed_rgb_max_abs': float(abs(repeat['rgb'] - native['rgb']).max()),
        'uncovered_background_xy': [20, 37], 'uncovered_background_history_visible': False,
        'background_native_depth_sentinel': float(native['depth'][0, 0]),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('calibrate', 'profile', 'pilot', 'frame'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--sequence')
    parser.add_argument('--frame', type=int)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.render.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.mode == 'calibrate':
            calibration(output)
            return
        oidn = OIDN(bpy.app.binary_path)
        settings = {
            'blender': bpy.app.version_string, 'build_hash': bpy.app.build_hash.decode(),
            'blender_python': platform.python_version(), 'blender_numpy': np.__version__, 'openexr': OpenEXR.__version__,
            'backend': 'CUDA', 'oidn': oidn.version, 'oidn_device': 'CPU', 'oidn_threads': 4,
            'resolution': MANIFEST['resolution'], 'fps': MANIFEST['fps'], 'cycles_threads': 6,
            'cycles_denoising': False, 'adaptive_sampling': False, 'animated_seed': False,
            'max_bounces': 6, 'diffuse_bounces': 4, 'glossy_bounces': 4,
            'sample_clamp_direct': 0, 'sample_clamp_indirect': 0,
            'motion_blur': False, 'depth_of_field': False, 'exposure_stops': 0, 'linear_space': 'Linear Rec.709',
        }
        files = ('configs/pilot_manifest.json', 'ntd/pilot_scenes.py', 'ntd/geometry.py', 'ntd/cycles.py', 'ntd/oidn.py', 'ntd/pilot_data.py')
        run_id = ':'.join([settings['build_hash'], oidn.version, *(digest(ROOT / f) for f in files)])
        try:
            for spec in MANIFEST['sequences']:
                if args.mode == 'frame' and args.sequence != spec['id']:
                    continue
                s, devices = setup(spec['family'], *MANIFEST['resolution'])
                settings['devices'] = devices
                if args.mode == 'profile':
                    frames = spec['profile']
                elif args.mode == 'frame':
                    frames = [args.frame]
                else:
                    frames = range(MANIFEST['frames'][0], MANIFEST['frames'][1] + 1)
                for frame in frames:
                    save_frame(s, output, spec, frame, run_id, oidn, settings)
        finally:
            oidn.close()


if __name__ == '__main__':
    main()
