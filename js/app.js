const dngInput = document.getElementById('dngInput');
const halfSizeToggle = document.getElementById('halfSizeToggle');
const statusEl = document.getElementById('status');
const previewCard = document.getElementById('previewCard');
const previewCanvas = document.getElementById('previewCanvas');
const metaGrid = document.getElementById('metaGrid');
const metaJson = document.getElementById('metaJson');
const logOutput = document.getElementById('logOutput');
const clearLogBtn = document.getElementById('clearLogBtn');

function log(msg) {
  const time = new Date().toLocaleTimeString([], { hour12: false });
  logOutput.textContent += `[${time}] ${msg}\n`;
  logOutput.scrollTop = logOutput.scrollHeight;
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle('error', isError);
}

clearLogBtn.addEventListener('click', () => {
  logOutput.textContent = '';
});

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

worker.onerror = (e) => {
  const msg = e.message || 'Worker failed to load.';
  log(`WORKER ERROR: ${msg}`);
  setStatus(msg, true);
};

worker.onmessage = (event) => {
  const msg = event.data;

  if (msg.type === 'log') {
    log(msg.message);
    return;
  }

  if (msg.type === 'error') {
    log(`ERROR: ${msg.message}`);
    setStatus(`Decode failed: ${msg.message}`, true);
    return;
  }

  if (msg.type === 'decoded') {
    const { width, height, rgba, metadata, timings } = msg;
    previewCanvas.width = width;
    previewCanvas.height = height;
    const ctx = previewCanvas.getContext('2d');
    ctx.putImageData(new ImageData(rgba, width, height), 0, 0);

    renderMetadata(metadata, width, height, timings);
    previewCard.classList.remove('hidden');

    const sec = (timings.decodeMs / 1000).toFixed(2);
    setStatus(`Decoded ${width} × ${height} in ${sec}s.`);
    log(`Done in ${sec}s (total ${(timings.totalMs / 1000).toFixed(2)}s).`);
  }
};

function formatShutter(shutter) {
  if (!shutter || shutter <= 0) return '—';
  return shutter < 1 ? `1/${Math.round(1 / shutter)}s` : `${shutter.toFixed(2)}s`;
}

function renderMetadata(meta, width, height, timings) {
  const camera = [meta.make, meta.model].filter(Boolean).join(' ') || 'Unknown';
  const items = [
    ['Camera', camera],
    ['Output Size', `${width} × ${height}`],
    ['Shutter', formatShutter(meta.shutter)],
    ['ISO', meta.isoSpeed ? `ISO ${Math.round(meta.isoSpeed)}` : '—'],
    ['Aperture', meta.aperture ? `f/${Number(meta.aperture).toFixed(1)}` : '—'],
    ['Decode Time', `${(timings.decodeMs / 1000).toFixed(2)}s`]
  ];

  metaGrid.innerHTML = items
    .map(
      ([label, val]) => `
        <div class="meta-item">
          <div class="meta-label">${label}</div>
          <div class="meta-val">${val}</div>
        </div>`
    )
    .join('');

  metaJson.textContent = JSON.stringify(meta, null, 2);
}

dngInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  try {
    setStatus(`Reading ${file.name}...`);
    log(`Selected: ${file.name} (${(file.size / 1048576).toFixed(1)} MB)`);
    const buffer = await file.arrayBuffer();

    worker.postMessage(
      {
        type: 'decode',
        fileName: file.name,
        halfSize: halfSizeToggle.checked,
        buffer
      },
      [buffer]
    );
  } catch (err) {
    log(`READ ERROR: ${err.message}`);
    setStatus(`Could not read file: ${err.message}`, true);
  } finally {
    // Allow re-selecting the same file to re-test full vs. half size
    dngInput.value = '';
  }
});

log('App initialized.');
