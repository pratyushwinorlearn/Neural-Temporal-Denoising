"""Export synchronized frame atlases and silent comparison clips from held-out predictions."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ntd.pilot_data import ROOT, atomic_json
from ntd.benchmark import BENCHMARKS, SHOWCASE
from ntd.corpus import ARTIFACTS, MANIFEST, SEQUENCES, SPP
from ntd.previews import board, image, title

ASSETS = ROOT / 'demo/assets'
VIDEO = ARTIFACTS / 'showcase'
LABELS = {'raw': 'Raw', 'oidn': 'OIDN', 'spatial': 'Spatial U-Net', 'recurrent': 'Recurrent U-Net',
          'gated': 'Gated U-Net', 'gated_no_temporal': 'Gated U-Net · reconstruction loss',
          'selected_no_history': 'Selected model · history off', 'reference': '256 spp reference'}


def atlas(frames, path, lossless=False):
    count, height, width = frames.shape[:3]
    columns = 6
    out = Image.new('RGB', (columns * width, ((count + columns - 1) // columns) * height))
    for i, frame in enumerate(frames):
        out.paste(image(frame), ((i % columns) * width, (i // columns) * height))
    out.save(path, 'WEBP', quality=90, method=4, lossless=lossless)


def colorize(x, start, end):
    return np.asarray(start) + x[..., None] * (np.asarray(end) - np.asarray(start))


def encode_clip(frames, labels, seq, output):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required for showcase clips')
    width, height = 1376, 352
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
               '-framerate', str(MANIFEST['fps']), '-i', '-', '-an', '-c:v', 'libx264',
               '-threads', '2', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for i in range(len(frames[0])):
            canvas, draw = board((width, height), f'{seq.replace("_", " ")}  ·  2 spp  ·  frame {i + 1:02d}')
            for j, (values, label) in enumerate(zip(frames, labels)):
                x = 18 + j * 272
                title(draw, (x, 49), label, 15, '#b8cada')
                canvas.paste(image(values[i]), (x, 75))
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError(f'Could not encode {output.name}')


def montage(folder, sequences):
    playlist = folder / 'showcase.concat'
    playlist.write_text(''.join(f"file '{seq['id']}.mp4'\n" for seq in sequences for _ in range(3)),
                        encoding='utf-8')
    try:
        subprocess.run([shutil.which('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat',
                        '-safe', '1', '-i', str(playlist), '-c:v', 'copy', '-an', '-movflags', '+faststart',
                        str(folder / 'ntd_showcase.mp4')], check=True)
    finally:
        playlist.unlink()


def export(benchmarks, assets, video):
    lock = json.loads((benchmarks / 'locked_selection.json').read_text(encoding='utf-8'))
    test = json.loads((benchmarks / 'test_summary.json').read_text(encoding='utf-8'))
    selected = lock['selected_temporal']
    methods = ['raw', 'oidn', 'spatial', selected, 'reference']
    sequences = []
    crops = Image.new('RGB', (875, 645), '#fafaf8')
    draw = ImageDraw.Draw(crops)
    title(draw, (18, 14), 'Held-out frames at 2 spp', 22, '#202527')
    for j, method in enumerate(methods):
        title(draw, (166 + j * 140, 51), LABELS[method].split(' · ')[0], 14, '#3e4a4b')
    for i, seq in enumerate(MANIFEST['showcase']):
        folder = assets / seq
        folder.mkdir(parents=True, exist_ok=True)
        with np.load(SHOWCASE / f'{seq}.npz', allow_pickle=False) as arrays:
            reference = arrays['reference']
            atlas(reference, folder / 'reference.webp')
            discontinuity = colorize(arrays['disocclusion'].astype(np.float32), (.04, .06, .09), (.99, .45, .29))
            atlas(discontinuity, folder / 'disocclusion.webp', lossless=True)
            for budget in SPP:
                for method in methods[:-1]:
                    rgb = arrays[f'{method}_{budget}']
                    atlas(rgb, folder / f'{method}_{budget}.webp')
                    error = np.clip(abs(rgb - reference).mean(axis=-1) * 4, 0, 1)
                    atlas(colorize(error, (.048, .06, .102), (1., .67, .23)), folder / f'error_{method}_{budget}.webp')
                gate = colorize(arrays[f'gate_{budget}'], (.045, .07, .11), (.45, .87, .82))
                atlas(gate, folder / f'gate_{budget}.webp')
            video.mkdir(parents=True, exist_ok=True)
            encode_clip([arrays[f'{method}_2'] for method in methods[:-1]] + [reference],
                        [LABELS[name] for name in methods], seq, video / f'{seq}.mp4')
            y = 76 + i * 140
            title(draw, (18, y + 5), seq.replace('_', ' '), 14, '#202527')
            title(draw, (18, y + 27), 'Frame 12 · 128 px crop', 12, '#565e60')
            for j, method in enumerate(methods):
                frame = reference[11] if method == 'reference' else arrays[f'{method}_2'][11]
                crops.paste(image(frame[64:192, 64:192]), (166 + j * 140, y))
        sequences.append({'id': seq, 'family': SEQUENCES[seq]['family'], 'condition': SEQUENCES[seq]['condition']})
        print('EXPORTED', seq, flush=True)
    rows = []
    for row in test['aggregate']:
        name = row['method']
        if name.startswith('fixed_'):
            label = f'Fixed blend ({lock["blend_alpha"]:.2f})'
        else:
            label = LABELS[name]
        rows.append({**row, 'label': label, 'reconstruction_ms': row['inference_ms'] + row['oidn_ms']})
    atomic_json(assets / 'index.json', {
        'fps': MANIFEST['fps'], 'shape': MANIFEST['resolution'], 'frame_count': MANIFEST['frames_per_sequence'],
        'columns': 6, 'budgets': list(SPP), 'sequences': sequences, 'temporal': selected,
        'gate_model': lock['gate_model'], 'gate_label': LABELS[lock['gate_model']],
        'methods': [{'id': name, 'label': LABELS[name]} for name in methods], 'metrics': rows,
        'test_sequences': len({r['sequence'] for r in test['by_sequence']}),
    })
    figures = ROOT / 'docs/figures'
    figures.mkdir(parents=True, exist_ok=True)
    crops.save(figures / 'heldout_crops.png')
    montage(video, sequences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--clips', type=Path, default=VIDEO)
    args = parser.parse_args()
    export(args.benchmarks, args.assets, args.clips)


if __name__ == '__main__':
    main()
