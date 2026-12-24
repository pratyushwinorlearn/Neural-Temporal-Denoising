"""Render inspection figures and silent side-by-side video from actual pilot pixels."""

import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ntd.pilot_data import SPP


def display(rgb):
    x = np.maximum(rgb, 0)
    x = x / (1 + x)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def image(rgb):
    return Image.fromarray(np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)).convert('RGB')


def title(draw, xy, text, size=16, color='#e9eef4'):
    try:
        font = ImageFont.truetype('arial.ttf', size)
    except OSError:
        font = ImageFont.load_default(size=size)
    draw.text(xy, text, fill=color, font=font)


def board(size, heading):
    canvas = Image.new('RGB', size, '#141c25')
    draw = ImageDraw.Draw(canvas)
    title(draw, (18, 10), heading, 22)
    return canvas, draw


def comparison(cases, path):
    canvas, draw = board((1272, 632), 'Spatial baseline · actual 76 × 76 crops at 2×')
    for index, (spec, a) in enumerate(cases):
        y = 48 + index * 200
        title(draw, (18, y + 8), spec['id'], 17)
        title(draw, (18, y + 33), f"Frame {spec['preview']:02d}", 15, '#a9bed0')
        x0, y0 = spec['crop_xy']
        title(draw, (18, y + 55), f'Crop ({x0}, {y0})', 13, '#a9bed0')
        keys = [(f'rgb_{spp}', f'Raw {spp} spp') for spp in SPP]
        keys += [(f'oidn_{spp}', f'OIDN {spp} spp') for spp in SPP]
        # Full samples use two columns per budget and keep the reference at the right.
        keys = [entry for pair in zip(keys[:3], keys[3:]) for entry in pair] + [('rgb_128', '128 spp')]
        for col, (key, label) in enumerate(keys):
            x = 136 + col * 160
            title(draw, (x, y), label, 14, '#a9bed0')
            crop = image(display(a[key][y0:y0 + 76, x0:x0 + 76]))
            canvas.paste(crop.resize((152, 152), Image.Resampling.NEAREST), (x, y + 23))
    canvas.save(path)


def reprojection(spec, a, previous, warped, usable, destination):
    canvas, draw = board((1080, 642), f"{spec['id']} · motion reprojection · frame {spec['preview']:02d}")
    valid = a['valid']
    rejected = a['history_in_bounds'] & ~a['history_visible']
    unsafe = a['history_visible'] & ~usable
    mask = np.empty_like(a['rgb_128'])
    mask[:] = [.14, .17, .22]
    mask[valid & ~a['history_in_bounds']] = [.23, .38, .82]
    mask[rejected] = [.96, .20, .27]
    mask[unsafe] = [.97, .65, .17]
    mask[usable] = [.19, .70, .52]
    ground_truth = display(a['rgb_128'])
    warped_rgb = display(warped)
    warp_display = warped_rgb.copy()
    warp_display[~usable] = mask[~usable] * .45
    overlay = ground_truth.copy()
    overlay[~usable] = .55 * mask[~usable] + .45 * overlay[~usable]
    error = np.clip(abs(ground_truth - warped_rgb) * 4, 0, 1)
    error[~usable] = 0
    depth = a['depth']
    low, high = np.quantile(depth[valid], [.02, .98])
    depth_image = np.where(valid, 1 - np.clip((depth - low) / max(high - low, .001), 0, 1), 0)
    motion = np.clip(np.linalg.norm(a['backward_flow'], axis=2) / 8, 0, 1)
    panels = [
        ('Previous · 128 spp', display(previous['rgb_128'])),
        ('Current · 128 spp', ground_truth),
        ('Previous warped to current', warp_display),
        ('History mask', mask),
        ('Rejection overlay', overlay),
        ('Warp disagreement ×4', error),
        ('Pixel-center depth', depth_image),
        ('Backward motion · 0–8 px', motion),
    ]
    for i, (label, rgb) in enumerate(panels):
        x, y = 18 + (i % 4) * 266, 47 + (i // 4) * 280
        title(draw, (x, y), label, 15, '#b8cada')
        canvas.paste(image(rgb), (x, y + 20))
    for x, label, color in (
            (18, 'Usable history', '#31b384'), (190, 'Newly visible', '#f53345'),
            (355, 'Bilinear footprint rejected', '#f7a62b'), (608, 'Outside previous view', '#3b61d1'),
            (842, 'No primary surface', '#a9bed0')):
        title(draw, (x, 615), label, 15, color)
    canvas.save(destination)


def calibration_figure(source, path):
    with np.load(source, allow_pickle=False) as fixture:
        canvas, draw = board((622, 296), 'Analytical translation · 16 px per Blender unit')
        visibility = np.zeros((64, 64, 3), np.float32)
        visibility[fixture['history_visible']] = [.19, .70, .52]
        hidden = fixture['history_in_bounds'] & ~fixture['history_visible']
        visibility[hidden] = [.96, .20, .27]
        for col, (label, rgb) in enumerate((('Previous frame 01', display(fixture['previous_rgb'])),
                                            ('Current frame 02', display(fixture['rgb'])),
                                            ('Green visible · red uncovered', visibility))):
            x = 18 + col * 199
            title(draw, (x, 47), label, 14, '#b8cada')
            canvas.paste(image(rgb).resize((186, 186), Image.Resampling.NEAREST), (x, 69))
        title(draw, (18, 267), 'Current to previous displacement on the cube is (−8, +4) px.', 15)
        canvas.save(path)


def video(spec, frames, path, fps):
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('FFmpeg is required to encode silent MP4 previews')
    width, height = 836, 352
    command = [
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
        '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2',
        '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame, a in frames:
            canvas, draw = board((width, height), f"{spec['id']}  /  frame {frame:02d}")
            for col, (key, label) in enumerate((
                    ('rgb_1', 'Raw · 1 spp'), ('oidn_1', 'OIDN · 1 spp'), ('rgb_128', 'Reference · 128 spp'))):
                x = 18 + col * 272
                title(draw, (x, 50), label, 16, '#b8cada')
                canvas.paste(image(display(a[key])), (x, 75))
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f'FFmpeg failed: {path}')
