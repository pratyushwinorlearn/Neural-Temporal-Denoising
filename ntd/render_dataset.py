"""Build final bundles with the calibrated Blender renderer and verified pilot inputs."""

import argparse
import msvcrt
import platform
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from ntd import cycles
from ntd.render_compat import accepts
from ntd.pilot_data import atomic_json, checked_metadata, digest, frame_path
from ntd.geometry import camera_matrices, raster
from ntd import scene_families
from ntd.corpus import FRAMES, MANIFEST, MANIFEST_SHA, SEQUENCES, SPP, levels, metadata, seed, specs
from ntd.oidn import OIDN


def reuse(pilot, spec, frame, expected, camera):
    if not spec['pilot']:
        return None
    path = frame_path(pilot, spec['id'], frame)
    try:
        record = checked_metadata(path, spec['id'], frame)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if any(record[key] != value for key, value in {**expected, **camera}.items()):
        raise ValueError(f'Pilot alignment differs for {spec["id"]}/{frame}')
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive), record


def store(scene, out, pilot, spec, frame, oidn, settings, fingerprint):
    path = frame_path(out, spec['id'], frame)
    try:
        info = metadata(out, spec, frame)
        if not accepts(info['fingerprint'], fingerprint, 'final'):
            raise ValueError('Renderer fingerprint changed')
    except (OSError, ValueError, KeyError, TypeError):
        pass
    else:
        return
    start = perf_counter()
    width, height = MANIFEST['resolution']
    scene.frame_set(frame)
    expected = cycles.state(scene)
    graph = cycles.bpy.context.evaluated_depsgraph_get()
    world, projection = camera_matrices(scene, graph, width, height)
    camera = {'camera_to_world': [list(row) for row in world], 'projection': [list(row) for row in projection]}
    inherited = reuse(pilot, spec, frame, expected, camera)
    all_levels = levels(spec, frame)
    records = {}
    if inherited:
        arrays, record = inherited
        for key, value in record['renders'].items():
            if int(key) in all_levels and value['seed'] == seed(spec, frame, int(key)):
                records[key] = {**value, 'reused_pilot': True}
            else:
                arrays.pop(f'rgb_{key}', None)
    else:
        arrays, _ = raster(scene, frame, width, height)
    stable = cycles.stable_region(arrays)
    guide_seconds = perf_counter() - start
    for spp in all_levels:
        if str(spp) in records:
            continue
        value = seed(spec, frame, spp)
        native, seconds = cycles.render(scene, out / 'render.exr', spp, value)
        if cycles.state(scene) != expected:
            raise RuntimeError(f'Scene changed across roles for {spec["id"]}/{frame}/{spp}')
        same = (native['index'] == arrays['object_id']) & stable
        agreement = float(same.sum() / stable.sum())
        p95 = float(np.quantile(abs(native['depth'][same] - arrays['depth'][same]), .95))
        if agreement < .97 or p95 > .065:
            raise ValueError(f'Alignment failed {spec["id"]}/{frame}/{spp}: {agreement=}, {p95=}')
        arrays[f'rgb_{spp}'] = native['rgb']
        record = {'frame_id': frame, 'seed': value, 'samples': spp, 'reused_pilot': False,
                  'render_seconds_including_exr_write': seconds,
                  'stable_object_agreement': agreement, 'stable_depth_abs_p95': p95}
        if spp in SPP:
            arrays[f'oidn_{spp}'], record['oidn_seconds'] = oidn.denoise(
                native['rgb'], native['albedo'], native['normal'])
        if spp == 4:
            arrays['cycles_vector_4'] = native['vector']
        records[str(spp)] = record
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(f'Non-finite data {spec["id"]}/{frame}')
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.pending')
    with pending.open('wb') as file:
        np.savez_compressed(file, **arrays)
    pending.replace(path)
    atomic_json(path.with_suffix('.json'), {
        'dataset': MANIFEST['dataset'], 'manifest_sha256': MANIFEST_SHA,
        'fingerprint': fingerprint, 'sequence_id': spec['id'], 'frame_id': frame,
        'scene_seed': spec['scene_seed'], 'family': spec['family'], 'split': spec['split'],
        'condition': spec['condition'], **expected, **camera, 'settings': settings,
        'renders': records, 'pilot_sha256': inherited[1]['sha256'] if inherited else None,
        'sha256': digest(path), 'geometry_or_reuse_seconds': guide_seconds,
        'wall_seconds': perf_counter() - start,
    })
    print(f'COMMITTED {spec["id"]}/{frame:04d} {perf_counter() - start:.2f}s', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('--split', default='all', choices=('all', 'train', 'validation', 'test'))
    parser.add_argument('--sequence', choices=SEQUENCES)
    parser.add_argument('--convergence', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.render.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        blender = cycles.bpy.app
        oidn = OIDN(blender.binary_path)
        fingerprint = ':'.join([blender.build_hash.decode(), oidn.version, MANIFEST_SHA, *(
            digest(ROOT / path) for path in ('ntd/render_dataset.py', 'ntd/scene_families.py', 'ntd/corpus.py',
                                            'ntd/pilot_scenes.py', 'ntd/geometry.py', 'ntd/cycles.py', 'ntd/oidn.py', 'ntd/pilot_data.py'))])
        try:
            for spec in specs(args.split):
                if args.sequence and args.sequence != spec['id']:
                    continue
                frames = MANIFEST['convergence'].get(spec['id'], []) if args.convergence else FRAMES
                if not frames:
                    continue
                if all(ready(out, spec, frame, fingerprint) for frame in frames):
                    print(f'VERIFIED SEQUENCE {spec["id"]} ({len(frames)} frames)', flush=True)
                    continue
                cycles.BUILDERS['research'] = lambda scene: scene_families.build(scene, spec)
                scene, devices = cycles.setup('research', *MANIFEST['resolution'])
                settings = {
                    'blender': blender.version_string, 'build_hash': blender.build_hash.decode(),
                    'blender_python': platform.python_version(), 'backend': 'CUDA', 'devices': devices,
                    'oidn': oidn.version, 'oidn_device': 'CPU', 'oidn_threads': 4,
                    'oidn_filter': 'RT HDR, same-render albedo and normal, cleanAux=false',
                    'resolution': MANIFEST['resolution'], 'fps': MANIFEST['fps'],
                    'max_bounces': 6, 'diffuse_bounces': 4, 'glossy_bounces': 4,
                    'cycles_denoising': False, 'adaptive_sampling': False, 'motion_blur': False,
                    'linear_space': 'Linear Rec.709', 'exposure_stops': 0,
                }
                for frame in frames:
                    store(scene, out, args.pilot, spec, frame, oidn, settings, fingerprint)
        finally:
            oidn.close()


def ready(out, spec, frame, fingerprint):
    try:
        return accepts(metadata(out, spec, frame)['fingerprint'], fingerprint, 'final')
    except (OSError, ValueError, KeyError, TypeError):
        return False


if __name__ == '__main__':
    main()
