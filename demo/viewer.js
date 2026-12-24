'use strict';

const get = id => document.getElementById(id);
const ui = Object.fromEntries([
  'stage', 'frame', 'status', 'dataset-label', 'divider', 'preview-labels', 'label-a', 'label-b',
  'play', 'previous', 'next', 'timeline', 'timecode', 'sequence', 'budgets', 'mode', 'legend',
  'method-a', 'method-b', 'method-pair', 'split', 'split-field', 'split-value', 'zoom', 'zoom-value',
  'metrics', 'caption', 'current-budget',
].map(id => [id, get(id)]));

const context = ui.frame.getContext('2d', { alpha: false });
const atlasCache = new Map();
let data, atlasPair, loadId = 0, spp = 2, frame = 0, playing = false, startFrame, anchor, animation, pointer;

function imageAt(url) {
  if (!atlasCache.has(url)) {
    const pic = new Image();
    const promise = new Promise((resolve, reject) => {
      pic.onload = () => resolve(pic);
      pic.onerror = () => { atlasCache.delete(url); reject(new Error('Missing comparison asset')); };
    });
    pic.src = url;
    atlasCache.set(url, promise);
    if (atlasCache.size > 22) atlasCache.delete(atlasCache.keys().next().value);
  }
  return atlasCache.get(url);
}

function asset(method) {
  const root = `assets/${ui.sequence.value}/`;
  if (ui.mode.value === 'error') return method === 'reference' ? null : `${root}error_${method}_${spp}.webp`;
  if (ui.mode.value === 'gate') return `${root}gate_${spp}.webp`;
  if (ui.mode.value === 'disocclusion') return `${root}disocclusion.webp`;
  return `${root}${method}${method === 'reference' ? '' : `_${spp}`}.webp`;
}

function comparing() {
  return ui.mode.value === 'reconstruction' || ui.mode.value === 'error';
}

function label(method) {
  return data.methods.find(x => x.id === method).label;
}

function setLegend() {
  const legends = {
    reconstruction: 'Drag the divider across the image to compare the same frame.',
    error: 'Mean absolute display RGB error. Dark is zero and amber is 0.25 or higher.',
    gate: `${data.gate_label}. Dark retains no history. Teal retains more history.`,
    disocclusion: 'Coral marks newly visible surfaces inside the previous camera view.',
  };
  ui.legend.textContent = legends[ui.mode.value];
}

async function refresh() {
  const generation = ++loadId;
  const split = comparing();
  ui['method-pair'].hidden = !split;
  ui['split-field'].hidden = !split;
  ui.stage.dataset.splittable = String(split);
  setLegend();
  ui.status.textContent = 'Loading frames…';
  ui.status.hidden = false;
  try {
    const pending = [asset(ui['method-a'].value)];
    if (split) pending.push(asset(ui['method-b'].value));
    const images = await Promise.all(pending.map(url => url ? imageAt(url) : null));
    if (generation !== loadId) return;
    atlasPair = images;
    ui['preview-labels'].hidden = !split;
    ui.divider.hidden = !split;
    ui['label-a'].textContent = label(ui['method-a'].value);
    ui['label-b'].textContent = label(ui['method-b'].value);
    ui.status.hidden = true;
    paint();
  } catch (error) {
    if (generation === loadId) ui.status.textContent = error.message;
  }
}

function paint() {
  if (!atlasPair) return;
  const [w, h] = data.shape;
  const zoom = Number(ui.zoom.value);
  const x = (frame % data.columns) * w + (w - w / zoom) / 2;
  const y = Math.floor(frame / data.columns) * h + (h - h / zoom) / 2;
  const size = ui.frame.width;
  const split = Number(ui.split.value);
  const draw = image => {
    if (image) {
      context.imageSmoothingEnabled = zoom === 1;
      context.drawImage(image, x, y, w / zoom, h / zoom, 0, 0, size, size);
    } else {
      context.fillStyle = '#0c0f1a';
      context.fillRect(0, 0, size, size);
    }
  };
  draw(atlasPair[0]);
  if (atlasPair.length > 1) {
    context.save();
    context.beginPath();
    context.rect(split * size / 100, 0, size, size);
    context.clip();
    draw(atlasPair[1]);
    context.restore();
  }
  ui.divider.style.left = `${split}%`;
  ui['split-value'].value = `${split}%`;
  ui['zoom-value'].value = `${zoom}×`;
  ui.timeline.value = frame + 1;
  ui.timecode.value = `${String(frame + 1).padStart(2, '0')} / ${data.frame_count}`;
}

function animate(now) {
  if (!playing) return;
  if (anchor === undefined) anchor = now;
  const next = (startFrame + Math.floor((now - anchor) * data.fps / 1000)) % data.frame_count;
  if (next !== frame) { frame = next; paint(); }
  animation = requestAnimationFrame(animate);
}

function playback(value) {
  cancelAnimationFrame(animation);
  playing = value;
  ui.play.textContent = playing ? 'Pause' : 'Play';
  if (playing) {
    anchor = undefined;
    startFrame = frame;
    animation = requestAnimationFrame(animate);
  }
}

function seek(value) {
  playback(false);
  frame = (value + data.frame_count) % data.frame_count;
  paint();
}

function populateTable() {
  ui.metrics.replaceChildren();
  for (const row of data.metrics.filter(row => row.spp === spp)) {
    const tr = document.createElement('tr');
    if (row.method === data.temporal) tr.className = 'selected';
    const fields = [row.label, `${row.psnr_db.toFixed(2)} dB`, row.ssim.toFixed(3),
      row.warped_temporal_mae.toFixed(4), `${row.reconstruction_ms.toFixed(2)} ms`, `${row.total_ms.toFixed(2)} ms`];
    for (const field of fields) {
      const td = document.createElement('td');
      td.textContent = field;
      tr.append(td);
    }
    ui.metrics.append(tr);
  }
  ui['current-budget'].textContent = `${spp} spp`;
}

function option(select, value, text) {
  const opt = document.createElement('option');
  opt.value = value;
  opt.textContent = text;
  select.append(opt);
}

function drag(event) {
  const box = ui.stage.getBoundingClientRect();
  ui.split.value = Math.max(0, Math.min(100, Math.round((event.clientX - box.left) * 100 / box.width)));
  paint();
}

async function init() {
  try {
    const response = await fetch('assets/index.json', { cache: 'no-store' });
    if (!response.ok) throw new Error('Run the local benchmark export to build the playback assets.');
    data = await response.json();
    ui['dataset-label'].textContent = `Held-out test · ${data.shape.join(' × ')} · ${data.fps} fps`;
    ui.caption.textContent = `${data.test_sequences} test clips · 256 spp reference · mean per frame`;
    ui.timeline.max = data.frame_count;
    ui.sequence.replaceChildren();
    for (const seq of data.sequences) {
      option(ui.sequence, seq.id, `${seq.id.replaceAll('_', ' ')} · ${seq.condition}`);
    }
    for (const select of [ui['method-a'], ui['method-b']]) {
      for (const method of data.methods) option(select, method.id, method.label);
    }
    ui['method-a'].value = 'raw';
    ui['method-b'].value = data.temporal;
    ui.play.addEventListener('click', () => playback(!playing));
    ui.previous.addEventListener('click', () => seek(frame - 1));
    ui.next.addEventListener('click', () => seek(frame + 1));
    ui.timeline.addEventListener('input', () => seek(Number(ui.timeline.value) - 1));
    ui.sequence.addEventListener('change', () => { seek(0); refresh(); });
    for (const select of [ui.mode, ui['method-a'], ui['method-b']]) select.addEventListener('change', refresh);
    for (const slider of [ui.zoom, ui.split]) slider.addEventListener('input', paint);
    ui.budgets.addEventListener('click', event => {
      const button = event.target.closest('button[data-spp]');
      if (!button) return;
      spp = Number(button.dataset.spp);
      for (const child of ui.budgets.children) child.setAttribute('aria-pressed', String(child === button));
      populateTable();
      refresh();
    });
    ui.stage.addEventListener('pointerdown', event => {
      if (!comparing()) return;
      pointer = event.pointerId;
      ui.stage.setPointerCapture(pointer);
      drag(event);
    });
    ui.stage.addEventListener('pointermove', event => { if (event.pointerId === pointer) drag(event); });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      ui.stage.addEventListener(name, () => { pointer = undefined; });
    }
    document.addEventListener('keydown', event => {
      if (['INPUT', 'BUTTON', 'SELECT'].includes(event.target.tagName)) return;
      if (event.code === 'Space') { event.preventDefault(); playback(!playing); }
      if (event.code === 'ArrowLeft') seek(frame - 1);
      if (event.code === 'ArrowRight') seek(frame + 1);
    });
    populateTable();
    await refresh();
  } catch (error) {
    ui.status.textContent = error.message;
  }
}

init();
