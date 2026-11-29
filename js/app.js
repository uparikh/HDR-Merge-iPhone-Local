const dngInput = document.getElementById('dngInput');
const statusEl = document.getElementById('status');
const progressWrap = document.getElementById('progressWrap');
const progressBar = document.getElementById('progressBar');
const editorSection = document.getElementById('editorSection');
const previewCanvas = document.getElementById('previewCanvas');
const comparePill = document.getElementById('comparePill');
const clippingToggleBtn = document.getElementById('clippingToggleBtn');
const resolutionBadge = document.getElementById('resolutionBadge');
const bracketList = document.getElementById('bracketList');
const exportJpgBtn = document.getElementById('exportJpgBtn');
const exportDngBtn = document.getElementById('exportDngBtn');
const resetSlidersBtn = document.getElementById('resetSlidersBtn');
const logOutput = document.getElementById('logOutput');
const clearLogBtn = document.getElementById('clearLogBtn');
const offlineBadge = document.getElementById('offlineBadge');

const modeButtons = document.querySelectorAll('.mode-btn');
const sliders = {
  exposure: document.getElementById('exposureSlider'),
  highlights: document.getElementById('highlightsSlider'),
  shadows: document.getElementById('shadowsSlider'),
  blacks: document.getElementById('blacksSlider'),
  whites: document.getElementById('whitesSlider'),
  dehaze: document.getElementById('dehazeSlider'),
  clarity: document.getElementById('claritySlider'),
  warmth: document.getElementById('warmthSlider'),
  contrast: document.getElementById('contrastSlider'),
  vibrance: document.getElementById('vibranceSlider')
};
const sliderVals = {
  exposure: document.getElementById('exposureVal'),
  highlights: document.getElementById('highlightsVal'),
  shadows: document.getElementById('shadowsVal'),
  blacks: document.getElementById('blacksVal'),
  whites: document.getElementById('whitesVal'),
  dehaze: document.getElementById('dehazeVal'),
  clarity: document.getElementById('clarityVal'),
  warmth: document.getElementById('warmthVal'),
  contrast: document.getElementById('contrastVal'),
  vibrance: document.getElementById('vibranceVal')
};

const DEFAULT_PARAMS = {
  mode: 'agx',
  exposure: 0,
  highlights: 0,
  shadows: 0,
  blacks: 0,
  whites: 0,
  dehaze: 15,
  clarity: 15,
  warmth: 0,
  contrast: 10,
  vibrance: 10
};

const params = { ...DEFAULT_PARAMS };

let isMerged = false;
let isBusy = false;
let renderTimer = null;
let showClipping = false;
let isComparingOriginal = false;

let lastMergedPreview = null; // { rgba, width, height }
let lastOrigPreview = null;   // { rgba, width, height }

function log(msg) {
  const time = new Date().toLocaleTimeString([], { hour12: false });
  logOutput.textContent += `[${time}] ${msg}\n`;
  logOutput.scrollTop = logOutput.scrollHeight;
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle('error', isError);
}

function setProgress(pct, visible = true) {
  progressWrap.classList.toggle('hidden', !visible);
  progressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function setExportButtonsDisabled(disabled) {
  exportJpgBtn.disabled = disabled;
  exportDngBtn.disabled = disabled;
}

function formatSigned(v) {
  return `${v > 0 ? '+' : ''}${v}`;
}

function syncSliderUI() {
  Object.keys(sliders).forEach((key) => {
    sliders[key].value = params[key];
  });

  sliderVals.exposure.textContent = `${params.exposure >= 0 ? '+' : ''}${params.exposure.toFixed(2)} EV`;
  sliderVals.highlights.textContent = formatSigned(params.highlights);
  sliderVals.shadows.textContent = formatSigned(params.shadows);
  sliderVals.blacks.textContent = formatSigned(params.blacks);
  sliderVals.whites.textContent = formatSigned(params.whites);
  sliderVals.dehaze.textContent = `${params.dehaze}`;
  sliderVals.clarity.textContent = formatSigned(params.clarity);
  sliderVals.warmth.textContent = formatSigned(params.warmth);
  sliderVals.contrast.textContent = formatSigned(params.contrast);
  sliderVals.vibrance.textContent = formatSigned(params.vibrance);

  modeButtons.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === params.mode);
  });
}

clearLogBtn.addEventListener('click', () => {
  logOutput.textContent = '';
});

// Register Offline PWA Service Worker
if ('serviceWorker' in navigator) {
  navigator.serviceWorker
    .register('./sw.js')
    .then(() => {
      offlineBadge.textContent = 'M4 • Offline Ready';
      log('Offline Service Worker active.');
    })
    .catch((err) => {
      log(`SW registration skipped: ${err.message}`);
    });
}

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

worker.onerror = (e) => {
  isBusy = false;
  setProgress(0, false);
  const msg = e.message || 'Worker failed to load.';
  log(`WORKER ERROR: ${msg}`);
  setStatus(msg, true);
};

worker.onmessage = async (event) => {
  const msg = event.data;

  if (msg.type === 'log') {
    log(msg.message);
    return;
  }

  if (msg.type === 'progress') {
    setProgress(msg.percent, true);
    setStatus(msg.label);
    return;
  }

  if (msg.type === 'error') {
    isBusy = false;
    setExportButtonsDisabled(!isMerged);
    setProgress(0, false);
    log(`ERROR: ${msg.message}`);
    setStatus(`Error: ${msg.message}`, true);
    return;
  }

  if (msg.type === 'merged') {
    isBusy = false;
    isMerged = true;
    setProgress(100, false);
    lastMergedPreview = { rgba: msg.rgba, width: msg.width, height: msg.height };
    lastOrigPreview = { rgba: msg.origRgba, width: msg.width, height: msg.height };
    redrawPreviewCanvas();
    resolutionBadge.textContent = `${msg.fullWidth} × ${msg.fullHeight}`;
    renderBracketSummary(msg.summary);
    editorSection.classList.remove('hidden');
    setExportButtonsDisabled(false);
    setStatus(`Merged ${msg.summary.length} brackets (${msg.fullWidth}×${msg.fullHeight}) in ${msg.totalSec}s.`);
    return;
  }

  if (msg.type === 'preview') {
    lastMergedPreview = { rgba: msg.rgba, width: msg.width, height: msg.height };
    redrawPreviewCanvas();
    return;
  }

  if (msg.type === 'exportReady') {
    try {
      setStatus('Encoding JPEG...');
      const blob = await encodeJpegBlob(msg.rgba, msg.width, msg.height, 0.94);
      const fileName = `DJI_HDR_${timestamp()}.jpg`;
      await shareOrDownload(blob, fileName, 'image/jpeg');
      setStatus(`Saved ${fileName} (${(blob.size / 1048576).toFixed(2)} MB).`);
      log(`Exported ${fileName} (${(blob.size / 1048576).toFixed(2)} MB).`);
    } catch (err) {
      handleSaveError(err);
    } finally {
      isBusy = false;
      setExportButtonsDisabled(false);
      setProgress(0, false);
    }
    return;
  }

  if (msg.type === 'dngReady') {
    try {
      const blob = new Blob([msg.buffer], { type: 'image/x-adobe-dng' });
      const fileName = `DJI_HDR_${timestamp()}.dng`;
      await shareOrDownload(blob, fileName, 'image/x-adobe-dng');
      setStatus(`Saved ${fileName} (${(blob.size / 1048576).toFixed(1)} MB).`);
      log(`Exported ${fileName} (${(blob.size / 1048576).toFixed(1)} MB).`);
    } catch (err) {
      handleSaveError(err);
    } finally {
      isBusy = false;
      setExportButtonsDisabled(false);
      setProgress(0, false);
    }
  }
};

function timestamp() {
  return new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
}

function handleSaveError(err) {
  if (err.name !== 'AbortError') {
    log(`SAVE ERROR: ${err.message}`);
    setStatus(`Save failed: ${err.message}`, true);
  } else {
    setStatus('Save cancelled.');
  }
}

function redrawPreviewCanvas() {
  const src = isComparingOriginal && lastOrigPreview ? lastOrigPreview : lastMergedPreview;
  if (!src) return;

  previewCanvas.width = src.width;
  previewCanvas.height = src.height;
  const ctx = previewCanvas.getContext('2d');

  if (!showClipping || isComparingOriginal) {
    ctx.putImageData(new ImageData(src.rgba, src.width, src.height), 0, 0);
    return;
  }

  // Highlight blown whites (>=253) in red and crushed blacks (<=2) in blue
  const out = new Uint8ClampedArray(src.rgba);
  for (let i = 0; i < out.length; i += 4) {
    const r = out[i];
    const g = out[i + 1];
    const b = out[i + 2];
    if (r >= 253 && g >= 253 && b >= 253) {
      out[i] = 255;
      out[i + 1] = 45;
      out[i + 2] = 45;
    } else if (r <= 2 && g <= 2 && b <= 2) {
      out[i] = 45;
      out[i + 1] = 130;
      out[i + 2] = 255;
    }
  }
  ctx.putImageData(new ImageData(out, src.width, src.height), 0, 0);
}

// Press-and-hold Before/After compare on preview canvas
function startCompare(e) {
  if (!lastOrigPreview) return;
  if (e.cancelable) e.preventDefault();
  isComparingOriginal = true;
  comparePill.classList.remove('hidden');
  redrawPreviewCanvas();
}

function endCompare() {
  if (!isComparingOriginal) return;
  isComparingOriginal = false;
  comparePill.classList.add('hidden');
  redrawPreviewCanvas();
}

previewCanvas.addEventListener('pointerdown', startCompare);
previewCanvas.addEventListener('pointerup', endCompare);
previewCanvas.addEventListener('pointercancel', endCompare);
previewCanvas.addEventListener('pointerleave', endCompare);
previewCanvas.addEventListener('contextmenu', (e) => e.preventDefault());

clippingToggleBtn.addEventListener('click', () => {
  showClipping = !showClipping;
  clippingToggleBtn.classList.toggle('active', showClipping);
  redrawPreviewCanvas();
});

function encodeJpegBlob(rgba, width, height, quality = 0.94) {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('JPEG encoding failed.'))),
      'image/jpeg',
      quality
    );
  });
}

async function shareOrDownload(blob, fileName, mimeType) {
  const file = new File([blob], fileName, { type: mimeType });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    await navigator.share({
      files: [file],
      title: 'Drone HDR Merge'
    });
    return;
  }

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function formatShutter(shutter) {
  if (!shutter || shutter <= 0) return '—';
  return shutter < 1 ? `1/${Math.round(1 / shutter)}s` : `${shutter.toFixed(2)}s`;
}

function renderBracketSummary(summary) {
  bracketList.innerHTML = summary
    .map(
      (b) => `
      <div class="bracket-row">
        <div>
          <strong>${b.evRel >= 0 ? '+' : ''}${b.evRel.toFixed(2)} EV</strong>
          ${b.isRef ? '<span class="ref-pill">REF</span>' : ''}
          <div class="bracket-sub">${formatShutter(b.shutter)} • ISO ${Math.round(b.iso)}</div>
        </div>
        <div class="bracket-align">
          ${b.isRef ? 'Anchor' : `Δ(${b.tx.toFixed(1)}, ${b.ty.toFixed(1)})px • ${b.deg.toFixed(2)}°`}
        </div>
      </div>`
    )
    .join('');
}

function schedulePreviewRender() {
  if (!isMerged || isBusy) return;
  clearTimeout(renderTimer);
  renderTimer = setTimeout(() => {
    worker.postMessage({ type: 'renderPreview', params: { ...params } });
  }, 60);
}

Object.entries(sliders).forEach(([key, el]) => {
  el.addEventListener('input', () => {
    params[key] = parseFloat(el.value);
    syncSliderUI();
    schedulePreviewRender();
  });
});

modeButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    params.mode = btn.dataset.mode;
    syncSliderUI();
    schedulePreviewRender();
  });
});

resetSlidersBtn.addEventListener('click', () => {
  Object.assign(params, DEFAULT_PARAMS, { mode: params.mode });
  syncSliderUI();
  schedulePreviewRender();
});

exportJpgBtn.addEventListener('click', () => {
  if (!isMerged || isBusy) return;
  isBusy = true;
  setExportButtonsDisabled(true);
  worker.postMessage({ type: 'exportJpg', params: { ...params } });
});

exportDngBtn.addEventListener('click', () => {
  if (!isMerged || isBusy) return;
  isBusy = true;
  setExportButtonsDisabled(true);
  worker.postMessage({ type: 'exportDng' });
});

dngInput.addEventListener('change', async (e) => {
  const fileList = Array.from(e.target.files || []);
  if (fileList.length === 0) return;

  if (fileList.length < 2) {
    setStatus('Please select 2 to 5 bracketed DNG files together.', true);
    dngInput.value = '';
    return;
  }

  if (fileList.length > 5) {
    setStatus('Select up to 5 brackets at a time to stay within iPhone memory limits.', true);
    dngInput.value = '';
    return;
  }

  try {
    isBusy = true;
    isMerged = false;
    lastMergedPreview = null;
    lastOrigPreview = null;
    setExportButtonsDisabled(true);
    setProgress(5, true);
    setStatus(`Loading ${fileList.length} DNG files...`);
    log(`Selected ${fileList.length} files: ${fileList.map((f) => f.name).join(', ')}`);

    const files = [];
    const transfers = [];
    for (const f of fileList) {
      const buffer = await f.arrayBuffer();
      files.push({ name: f.name, buffer });
      transfers.push(buffer);
    }

    worker.postMessage({ type: 'merge', files, params: { ...params } }, transfers);
  } catch (err) {
    isBusy = false;
    setProgress(0, false);
    log(`READ ERROR: ${err.message}`);
    setStatus(`Could not read files: ${err.message}`, true);
  } finally {
    dngInput.value = '';
  }
});

syncSliderUI();
log('App initialized (Milestone 4 Pro).');
