import { initWLibraw } from 'https://cdn.jsdelivr.net/npm/@wasmedia/wlibraw@0.2.0/dist/index.js';
import { buildGrayProxy, alignToReference, computeOverlapCrop } from './align.js';
import { buildPreviewHdr, toneMapBuffer } from './tonemap.js';

let wlibrawPromise = null;

// Persistent merged HDR state in Worker memory
let state = {
  hdrRgb: null,
  width: 0,
  height: 0,
  previewHdr: null,
  previewW: 0,
  previewH: 0,
  refMeta: null
};

// Precomputed sRGB -> Linear LUT (fallback if decoder returns 8-bit)
const SRGB_TO_LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function getWLibraw() {
  if (!wlibrawPromise) {
    postLog('Loading LibRaw WebAssembly module...');
    wlibrawPromise = initWLibraw().then((inst) => {
      postLog('LibRaw WASM ready.');
      return inst;
    });
  }
  return wlibrawPromise;
}

function postLog(message) {
  self.postMessage({ type: 'log', message });
}

function postProgress(percent, label) {
  self.postMessage({ type: 'progress', percent, label });
}

/**
 * Extracts normalized [0..1] linear RGB Float32Array from a wlibraw image handle.
 * Handles both 16-bit linear and 8-bit sRGB gracefully.
 */
function extractLinearRgb(imageHandle) {
  const width = imageHandle.width;
  const height = imageHandle.height;
  const bits = imageHandle.bits || 8;
  const colors = imageHandle.colors || 3;
  const n = width * height;
  const rgb = new Float32Array(n * 3);

  if (bits === 16 && imageHandle.data) {
    const raw = imageHandle.data;
    const inv = 1 / 65535;
    if (raw instanceof Uint16Array) {
      for (let i = 0; i < n; i++) {
        const s = i * colors;
        const d = i * 3;
        rgb[d] = raw[s] * inv;
        rgb[d + 1] = raw[s + 1] * inv;
        rgb[d + 2] = raw[s + 2] * inv;
      }
      return { rgb, width, height, bits: 16 };
    }
    if (raw instanceof Uint8Array && raw.byteLength >= n * colors * 2) {
      for (let i = 0; i < n; i++) {
        const s = i * colors * 2;
        const d = i * 3;
        rgb[d] = (raw[s] | (raw[s + 1] << 8)) * inv;
        rgb[d + 1] = (raw[s + 2] | (raw[s + 3] << 8)) * inv;
        rgb[d + 2] = (raw[s + 4] | (raw[s + 5] << 8)) * inv;
      }
      return { rgb, width, height, bits: 16 };
    }
  }

  // Fallback: 8-bit RGBA via toImageData(), linearized with sRGB LUT
  const imgData = imageHandle.toImageData();
  const data = imgData.data;
  for (let i = 0; i < n; i++) {
    const s = i * 4;
    const d = i * 3;
    rgb[d] = SRGB_TO_LIN[data[s]];
    rgb[d + 1] = SRGB_TO_LIN[data[s + 1]];
    rgb[d + 2] = SRGB_TO_LIN[data[s + 2]];
  }
  return { rgb, width: imgData.width, height: imgData.height, bits: 8 };
}

/**
 * Smooth hat weighting function: trusts midtones, ignores blown highlights & crushed shadows.
 */
function exposureWeight(v, isDarkest, isBrightest) {
  if (v >= 0.96) return isDarkest ? 0.05 : 0;
  if (v <= 0.015) return isBrightest ? 0.05 : 0;
  // Bell curve peaking at 0.5
  const d = (v - 0.5) / 0.32;
  return Math.exp(-0.5 * d * d) + 0.01;
}

function sampleLinearBilinear(rgb, w, h, x, y, out3) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return false;

  const fx = x - x0;
  const fy = y - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const i00 = (y0 * w + x0) * 3;
  const i10 = i00 + 3;
  const i01 = i00 + w * 3;
  const i11 = i01 + 3;

  out3[0] = rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11;
  out3[1] = rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11;
  out3[2] = rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11;
  return true;
}

/**
 * Measures empirical midtone gain between aligned bracket and reference frame.
 * Protects against any hidden auto-brightness scaling inside LibRaw.
 */
function estimateEmpiricalRatio(refRgb, movRgb, w, h, t) {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const cos = Math.cos(t.theta);
  const sin = Math.sin(t.theta);
  const sample = new Float32Array(3);
  const ratios = [];

  const step = Math.max(8, Math.floor(Math.min(w, h) / 48));
  for (let y = step; y < h - step; y += step) {
    const v = y - cy;
    for (let x = step; x < w - step; x += step) {
      const i = (y * w + x) * 3;
      const rLum = 0.2126 * refRgb[i] + 0.7152 * refRgb[i + 1] + 0.0722 * refRgb[i + 2];
      if (rLum < 0.08 || rLum > 0.72) continue;

      const u = x - cx;
      const xp = cos * u - sin * v + cx + t.tx;
      const yp = sin * u + cos * v + cy + t.ty;
      if (!sampleLinearBilinear(movRgb, w, h, xp, yp, sample)) continue;

      const mLum = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
      if (mLum < 0.08 || mLum > 0.72) continue;

      ratios.push(mLum / rLum);
    }
  }

  if (ratios.length < 25) return null;
  ratios.sort((a, b) => a - b);
  return ratios[ratios.length >> 1];
}

self.onmessage = async (event) => {
  const msg = event.data;

  if (msg.type === 'merge') {
    await handleMerge(msg.files, msg.params);
  } else if (msg.type === 'renderPreview') {
    handleRenderPreview(msg.params);
  } else if (msg.type === 'exportJpg') {
    handleExportJpg(msg.params);
  }
};

async function handleMerge(files, initialParams) {
  const tStart = performance.now();

  try {
    // Free any previous HDR state first to keep Safari RAM low
    state.hdrRgb = null;
    state.previewHdr = null;

    const wlibraw = await getWLibraw();
    const count = files.length;
    if (count < 2) {
      throw new Error('Select at least 2 bracketed DNG files to merge.');
    }

    // -----------------------------------------------------------------------
    // PASS 1: Read EXIF & build ~640px grayscale proxies (one file at a time)
    // -----------------------------------------------------------------------
    const items = [];
    for (let i = 0; i < count; i++) {
      postProgress(Math.round((i / count) * 25), `Reading bracket ${i + 1}/${count}...`);
      let fh = null;
      let ih = null;
      try {
        const bytes = new Uint8Array(files[i].buffer);
        fh = wlibraw.open(bytes);
        const meta = fh.metadata ? { ...fh.metadata } : {};
        ih = fh.decode({ halfSize: true, useCameraWb: true });
        const imgData = ih.toImageData();
        const proxy = buildGrayProxy(imgData.data, imgData.width, imgData.height, 4, 640);

        const shutter = meta.shutter || 1 / 100;
        const iso = meta.isoSpeed || 100;
        const evScore = Math.log2(Math.max(1e-7, shutter * iso));

        items.push({
          name: files[i].name,
          buffer: files[i].buffer,
          meta,
          shutter,
          iso,
          evScore,
          proxy
        });
      } finally {
        try { ih?.free?.(); } catch {}
        try { fh?.close?.(); } catch {}
      }
    }

    // Sort darkest -> brightest, choose middle frame as reference
    items.sort((a, b) => a.evScore - b.evScore);
    const refIdx = Math.floor(count / 2);
    const refItem = items[refIdx];
    const refEv = refItem.evScore;

    items.forEach((it) => {
      it.evRel = it.evScore - refEv;
    });

    postLog(
      `Sorted ${count} brackets. Reference: ${refItem.name} (1/${Math.round(1 / refItem.shutter)}s, ISO ${Math.round(refItem.iso)}).`
    );

    // -----------------------------------------------------------------------
    // PASS 2: Align all proxies to reference frame (MTB + Sub-Pixel ECC)
    // -----------------------------------------------------------------------
    const proxyTransforms = [];
    for (let i = 0; i < count; i++) {
      if (i === refIdx) {
        proxyTransforms.push({ tx: 0, ty: 0, theta: 0, correlation: 1 });
        continue;
      }
      postProgress(25 + Math.round((i / count) * 20), `Aligning bracket ${i + 1}/${count}...`);
      const t = alignToReference(
        refItem.proxy,
        items[i].proxy,
        refItem.proxy.width,
        refItem.proxy.height
      );
      proxyTransforms.push(t);
    }

    // Free proxy memory before full-res decoding
    const proxyW = refItem.proxy.width;
    const proxyH = refItem.proxy.height;
    items.forEach((it) => { it.proxy = null; });

    // -----------------------------------------------------------------------
    // PASS 3: Streaming Full-Res Decode & Linear Radiance Merge
    // -----------------------------------------------------------------------
    postProgress(48, `Decoding reference frame (full-res)...`);
    let refDecode = decodeFullLinear(wlibraw, refItem);
    const fullW = refDecode.width;
    const fullH = refDecode.height;
    const numPixels = fullW * fullH;

    postLog(`Full-res decode: ${fullW}×${fullH} (${refDecode.bits}-bit linear pipeline).`);

    // Scale proxy alignment transforms to exact full-res coordinates
    const scaleX = fullW / proxyW;
    const scaleY = fullH / proxyH;
    const transforms = proxyTransforms.map((t) => ({
      tx: t.tx * scaleX,
      ty: t.ty * scaleY,
      theta: t.theta,
      correlation: t.correlation
    }));

    const crop = computeOverlapCrop(fullW, fullH, transforms, 2);
    postLog(
      `Overlap crop: ${crop.width}×${crop.height} (trimmed ${fullW - crop.width}px W, ${fullH - crop.height}px H).`
    );

    // Allocate persistent HDR accumulator (~195 MB total for 12MP)
    const hdrRgb = new Float32Array(numPixels * 3);
    const hdrWeight = new Float32Array(numPixels);

    // Accumulate reference frame (exposure ratio = 1.0)
    const refRgb = refDecode.rgb;
    for (let i = 0; i < numPixels; i++) {
      const idx = i * 3;
      const r = refRgb[idx];
      const g = refRgb[idx + 1];
      const b = refRgb[idx + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const w = exposureWeight(lum, refIdx === 0, refIdx === count - 1);

      hdrRgb[idx] = r * w;
      hdrRgb[idx + 1] = g * w;
      hdrRgb[idx + 2] = b * w;
      hdrWeight[i] = w;
    }

    // Release raw buffer of reference frame
    refItem.buffer = null;

    // Decode & merge remaining brackets ONE AT A TIME
    const cx = fullW * 0.5;
    const cy = fullH * 0.5;
    const sample = new Float32Array(3);
    let mergedDone = 1;

    for (let i = 0; i < count; i++) {
      if (i === refIdx) continue;
      mergedDone++;
      const pct = 50 + Math.round((mergedDone / count) * 35);
      postProgress(pct, `Merging bracket ${mergedDone}/${count}...`);

      const it = items[i];
      const t = transforms[i];
      const decoded = decodeFullLinear(wlibraw, it);
      it.buffer = null; // Free 24 MB raw buffer immediately

      const exifRatio = Math.pow(2, it.evRel);
      const empRatio = estimateEmpiricalRatio(refRgb, decoded.rgb, fullW, fullH, t);
      // Use empirical ratio if LibRaw auto-scaled exposure, otherwise stick to exact EXIF ratio
      const ratio =
        empRatio && Math.abs(Math.log2(empRatio / exifRatio)) > 0.25 ? empRatio : exifRatio;
      const invRatio = 1 / ratio;

      postLog(
        `Bracket ${i + 1} (${it.evRel >= 0 ? '+' : ''}${it.evRel.toFixed(2)} EV): shift (${t.tx.toFixed(1)}, ${t.ty.toFixed(1)})px, rot ${((t.theta * 180) / Math.PI).toFixed(2)}°, gain ${ratio.toFixed(2)}x`
      );

      const cos = Math.cos(t.theta);
      const sin = Math.sin(t.theta);
      const isDarkest = i === 0;
      const isBrightest = i === count - 1;
      const movRgb = decoded.rgb;

      for (let y = crop.y; y < crop.y + crop.height; y++) {
        const v = y - cy;
        const rowOffset = y * fullW;

        for (let x = crop.x; x < crop.x + crop.width; x++) {
          const u = x - cx;
          const xp = cos * u - sin * v + cx + t.tx;
          const yp = sin * u + cos * v + cy + t.ty;

          if (!sampleLinearBilinear(movRgb, fullW, fullH, xp, yp, sample)) continue;

          const mLum = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
          let w = exposureWeight(mLum, isDarkest, isBrightest);
          if (w <= 0) continue;

          const pIdx = rowOffset + x;
          const idx = pIdx * 3;
          const normR = sample[0] * invRatio;
          const normG = sample[1] * invRatio;
          const normB = sample[2] * invRatio;

          // Basic de-ghosting: if reference pixel is well-exposed and this bracket diverges
          // sharply (moving clouds/water/cars), attenuate this bracket's weight
          const rLum = 0.2126 * refRgb[idx] + 0.7152 * refRgb[idx + 1] + 0.0722 * refRgb[idx + 2];
          if (rLum > 0.05 && rLum < 0.85) {
            const normLum = mLum * invRatio;
            const relDiff = Math.abs(normLum - rLum) / (rLum + 0.04);
            if (relDiff > 0.45) {
              w *= Math.exp(-3.0 * (relDiff - 0.45));
            }
          }

          hdrRgb[idx] += normR * w;
          hdrRgb[idx + 1] += normG * w;
          hdrRgb[idx + 2] += normB * w;
          hdrWeight[pIdx] += w;
        }
      }
    }

    // Free reference RGB buffer
    refDecode = null;

    // -----------------------------------------------------------------------
    // PASS 4: Normalize & Crop into Final Persistent HDR Buffer
    // -----------------------------------------------------------------------
    postProgress(88, 'Finalizing HDR buffer & rendering preview...');
    const cw = crop.width;
    const ch = crop.height;
    const finalHdr = new Float32Array(cw * ch * 3);

    for (let y = 0; y < ch; y++) {
      const sy = crop.y + y;
      const srcRow = sy * fullW;
      const dstRow = y * cw;

      for (let x = 0; x < cw; x++) {
        const sp = srcRow + (crop.x + x);
        const w = hdrWeight[sp];
        const si = sp * 3;
        const di = (dstRow + x) * 3;

        if (w > 1e-6) {
          const inv = 1 / w;
          finalHdr[di] = hdrRgb[si] * inv;
          finalHdr[di + 1] = hdrRgb[si + 1] * inv;
          finalHdr[di + 2] = hdrRgb[si + 2] * inv;
        }
      }
    }

    // Store compact cropped HDR buffer & ~1MP preview proxy
    state.hdrRgb = finalHdr;
    state.width = cw;
    state.height = ch;
    state.refMeta = refItem.meta;

    const preview = buildPreviewHdr(finalHdr, cw, ch, 1000);
    state.previewHdr = preview.data;
    state.previewW = preview.width;
    state.previewH = preview.height;

    const rgba = toneMapBuffer(state.previewHdr, state.previewW, state.previewH, initialParams);
    const totalSec = ((performance.now() - tStart) / 1000).toFixed(1);

    const summary = items.map((it, idx) => ({
      name: it.name,
      shutter: it.shutter,
      iso: it.iso,
      evRel: it.evRel,
      isRef: idx === refIdx,
      tx: transforms[idx].tx,
      ty: transforms[idx].ty,
      deg: (transforms[idx].theta * 180) / Math.PI
    }));

    postProgress(100, `Merged ${count} brackets in ${totalSec}s.`);
    self.postMessage(
      {
        type: 'merged',
        width: state.previewW,
        height: state.previewH,
        fullWidth: cw,
        fullHeight: ch,
        rgba,
        summary,
        totalSec
      },
      [rgba.buffer]
    );
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
}

function decodeFullLinear(wlibraw, item) {
  let fh = null;
  let ih = null;
  try {
    const bytes = new Uint8Array(item.buffer);
    fh = wlibraw.open(bytes);
    ih = fh.decode({
      halfSize: false,
      useCameraWb: true,
      outputBps: 16,
      noAutoBright: true,
      gamma: [1, 1]
    });
    return extractLinearRgb(ih);
  } finally {
    try { ih?.free?.(); } catch {}
    try { fh?.close?.(); } catch {}
  }
}

function handleRenderPreview(params) {
  if (!state.previewHdr) return;
  try {
    const t0 = performance.now();
    const rgba = toneMapBuffer(state.previewHdr, state.previewW, state.previewH, params);
    const ms = Math.round(performance.now() - t0);
    self.postMessage(
      {
        type: 'preview',
        width: state.previewW,
        height: state.previewH,
        rgba,
        ms
      },
      [rgba.buffer]
    );
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
}

function handleExportJpg(params) {
  if (!state.hdrRgb) return;
  try {
    const t0 = performance.now();
    postProgress(92, `Rendering full ${state.width}×${state.height} JPG...`);
    const rgba = toneMapBuffer(state.hdrRgb, state.width, state.height, params);
    const sec = ((performance.now() - t0) / 1000).toFixed(2);
    postLog(`Full-res tone-map completed in ${sec}s.`);
    self.postMessage(
      {
        type: 'exportReady',
        width: state.width,
        height: state.height,
        rgba
      },
      [rgba.buffer]
    );
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
}
