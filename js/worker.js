import { initWLibraw } from 'https://cdn.jsdelivr.net/npm/@wasmedia/wlibraw@0.2.0/dist/index.js';

let wlibrawPromise = null;

function getWLibraw() {
  if (!wlibrawPromise) {
    self.postMessage({ type: 'log', message: 'Loading LibRaw WebAssembly module...' });
    wlibrawPromise = initWLibraw().then((instance) => {
      self.postMessage({ type: 'log', message: 'LibRaw WASM ready.' });
      return instance;
    });
  }
  return wlibrawPromise;
}

self.onmessage = async (event) => {
  const { type, buffer, fileName, halfSize } = event.data;
  if (type !== 'decode') return;

  const t0 = performance.now();
  let fileHandle = null;
  let imageHandle = null;

  try {
    const wlibraw = await getWLibraw();
    const tInit = performance.now();

    const bytes = new Uint8Array(buffer);
    self.postMessage({
      type: 'log',
      message: `Opening ${fileName} (${(bytes.byteLength / 1048576).toFixed(1)} MB)...`
    });

    fileHandle = wlibraw.open(bytes);
    const metadata = fileHandle.metadata ? { ...fileHandle.metadata } : {};

    self.postMessage({
      type: 'log',
      message: `Decoding (${halfSize ? 'half-size' : 'full 12MP'})...`
    });

    imageHandle = fileHandle.decode({
      halfSize: Boolean(halfSize),
      useCameraWb: true
    });

    const imgData = imageHandle.toImageData();
    const rgbaCopy = new Uint8ClampedArray(imgData.data);
    const tEnd = performance.now();

    self.postMessage(
      {
        type: 'decoded',
        width: imgData.width,
        height: imgData.height,
        rgba: rgbaCopy,
        metadata,
        timings: {
          initMs: Math.round(tInit - t0),
          decodeMs: Math.round(tEnd - tInit),
          totalMs: Math.round(tEnd - t0)
        }
      },
      [rgbaCopy.buffer]
    );
  } catch (err) {
    self.postMessage({
      type: 'error',
      message: err?.message || String(err)
    });
  } finally {
    try { imageHandle?.free?.(); } catch {}
    try { fileHandle?.close?.(); } catch {}
  }
};
