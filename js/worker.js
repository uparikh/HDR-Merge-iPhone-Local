import { initWLibraw } from 'https://cdn.jsdelivr.net/npm/@wasmedia/wlibraw@0.2.0/dist/index.js';
import { buildGrayProxy, alignToReference, computeOverlapCrop } from './align.js';
import { buildPreviewHdr, buildOriginalPreviewRgba, toneMapBuffer } from './tonemap.js';
import { encodeLinearDng, extractDngLensTags, parseOpcodeList3GainMaps } from './dng-writer.js';

let wlibrawPromise = null;

let state = {
  hdrRgb: null,
  width: 0,
  height: 0,
  previewHdr: null,
  previewW: 0,
  previewH: 0,
  refMeta: null,
  refLensTags: null,
  gainCtx: null
};

// Lossless 16-bit BT.709 (LibRaw default gamma [2.222, 4.5]) -> Linear LUT (256 KB)
const BT709_16_TO_LIN = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  const v = i / 65535;
  BT709_16_TO_LIN[i] = v < 0.081 ? v / 4.5 : Math.pow((v + 0.099) / 1.099, 2.2222222);
}

// Fallback 8-bit sRGB -> Linear LUT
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

function extractLinearRgb(imageHandle) {
  const width = imageHandle.width;
  const height = imageHandle.height;
  const colors = imageHandle.colors || 3;
  const bits = imageHandle.bits || 8;
  const n = width * height;
  const rgb = new Float32Array(n * 3);

  if (bits === 16 && typeof imageHandle.toUint16Array === 'function') {
    const raw = imageHandle.toUint16Array();
    for (let i = 0; i < n; i++) {
      const s = i * colors;
      const d = i * 3;
      rgb[d] = BT709_16_TO_LIN[raw[s]];
      rgb[d + 1] = BT709_16_TO_LIN[raw[s + 1]];
      rgb[d + 2] = BT709_16_TO_LIN[raw[s + 2]];
    }
    return { rgb, width, height, bits: 16 };
  }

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
 * Photon-noise SNR weighting: weights by exposure ratio squared while smoothly
 * rolling off any pixel approaching saturation on its maximum color channel.
 */
function snrWeight(maxCh, linLum, ratioSq, isDarkest, isBrightest) {
  if (maxCh >= 0.96) return isDarkest ? 1e-4 : 0;

  let hlFade = 1.0;
  if (maxCh > 0.80) {
    const t = (0.96 - maxCh) / 0.16;
    hlFade = t * t * (3 - 2 * t);
  }

  let shFade = 1.0;
  if (!isBrightest && linLum < 0.0025) {
    shFade = Math.max(0.15, linLum / 0.0025);
  }

  return ratioSq * hlFade * shFade + (isDarkest ? 1e-5 : 0);
}

/**
 * Builds a fast 2x downsampled luminance patch map (~12 MB at 12MP) for neighborhood de-ghosting.
 */
function buildHalfLumPatch(rgb, w, h) {
  const hw = Math.max(1, w >> 1);
  const hh = Math.max(1, h >> 1);
  const out = new Float32Array(hw * hh);

  for (let y = 0; y < hh; y++) {
    const sy0 = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy0 + 1);
    const r0 = sy0 * w;
    const r1 = sy1 * w;
    const outRow = y * hw;

    for (let x = 0; x < hw; x++) {
      const sx0 = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx0 + 1);

      const i0 = (r0 + sx0) * 3;
      const i1 = (r0 + sx1) * 3;
      const i2 = (r1 + sx0) * 3;
      const i3 = (r1 + sx1) * 3;

      const r = (rgb[i0] + rgb[i1] + rgb[i2] + rgb[i3]) * 0.25;
      const g = (rgb[i0 + 1] + rgb[i1 + 1] + rgb[i2 + 1] + rgb[i3 + 1]) * 0.25;
      const b = (rgb[i0 + 2] + rgb[i1 + 2] + rgb[i2 + 2] + rgb[i3 + 2]) * 0.25;
      out[outRow + x] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
  }
  return { data: out, width: hw, height: hh };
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

function estimateEmpiricalRatio(refLum, movRgb, w, h, t) {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const cos = Math.cos(t.theta);
  const sin = Math.sin(t.theta);
  const sample = new Float32Array(3);
  const ratios = [];

  const step = Math.max(8, Math.floor(Math.min(w, h) / 48));
  for (let y = step; y < h - step; y += step) {
    const v = y - cy;
    const row = y * w;
    for (let x = step; x < w - step; x += step) {
      const rLum = refLum[row + x];
      if (rLum < 0.02 || rLum > 0.6) continue;

      const u = x - cx;
      const xp = cos * u - sin * v + cx + t.tx;
      const yp = sin * u + cos * v + cy + t.ty;
      if (!sampleLinearBilinear(movRgb, w, h, xp, yp, sample)) continue;

      const mLum = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
      if (mLum < 0.02 || mLum > 0.6) continue;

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
  } else if (msg.type === 'exportDng') {
    handleExportDng();
  }
};

async function handleMerge(files, initialParams) {
  const tStart = performance.now();

  try {
    state.hdrRgb = null;
    state.previewHdr = null;
    state.refLensTags = null;
    state.gainCtx = null;

    const wlibraw = await getWLibraw();
    const count = files.length;
    if (count < 2) {
      throw new Error('Select at least 2 bracketed DNG files to merge.');
    }

    // PASS 1: EXIF + ~640px grayscale proxies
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

    items.sort((a, b) => a.evScore - b.evScore);
    const refIdx = Math.floor(count / 2);
    const refItem = items[refIdx];
    const refEv = refItem.evScore;
    items.forEach((it) => { it.evRel = it.evScore - refEv; });

    postLog(
      `Sorted ${count} brackets. Reference: ${refItem.name} (1/${Math.round(1 / refItem.shutter)}s, ISO ${Math.round(refItem.iso)}).`
    );

    // Extract DJI OpcodeList3 & parse GainMaps for in-app JPG vignette correction
    const refLensTags = extractDngLensTags(refItem.buffer);
    const gainMaps = parseOpcodeList3GainMaps(refLensTags.opcodeList3);
    postLog(
      `Lens tags: OpcodeList3=${refLensTags.opcodeList3 ? refLensTags.opcodeList3.byteLength + 'B' : 'none'}, parsed ${gainMaps.length} GainMap(s).`
    );

    // PASS 2: Align proxies to reference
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

    const proxyW = refItem.proxy.width;
    const proxyH = refItem.proxy.height;
    items.forEach((it) => { it.proxy = null; });

    // PASS 3: Streaming Full-Res 16-bit Linear Decode & SNR Radiance Merge
    postProgress(48, 'Decoding reference frame (16-bit linear)...');
    let refDecode = decodeFullLinear(wlibraw, refItem, true);
    const fullW = refDecode.width;
    const fullH = refDecode.height;
    const numPixels = fullW * fullH;

    const scaleX = fullW / proxyW;
    const scaleY = fullH / proxyH;
    const transforms = proxyTransforms.map((t) => ({
      tx: t.tx * scaleX,
      ty: t.ty * scaleY,
      theta: t.theta,
      correlation: t.correlation
    }));

    const crop = computeOverlapCrop(fullW, fullH, transforms, 2);
    const gainCtx = {
      gainMaps,
      cropX: crop.x,
      cropY: crop.y,
      cropW: crop.width,
      cropH: crop.height,
      fullW,
      fullH
    };
    postLog(
      `Overlap crop: ${crop.width}×${crop.height} (trimmed ${fullW - crop.width}px W, ${fullH - crop.height}px H).`
    );

    // Build pixel-aligned Before/After original preview BEFORE freeing refRgb (~97 MB RAM saved!)
    const prevScale = Math.min(1, 1000 / Math.max(crop.width, crop.height));
    const targetPrevW = Math.max(64, Math.round(crop.width * prevScale));
    const targetPrevH = Math.max(64, Math.round(crop.height * prevScale));
    const origPreviewRgba = buildOriginalPreviewRgba(
      refDecode.rgb,
      fullW,
      fullH,
      crop,
      targetPrevW,
      targetPrevH,
      gainCtx
    );

    // Build compact luminance + 2x patch map for de-ghosting, then release full refRgb
    const refPatch = buildHalfLumPatch(refDecode.rgb, fullW, fullH);
    const refLum = new Float32Array(numPixels);
    const hdrRgb = new Float32Array(numPixels * 3);
    const hdrWeight = new Float32Array(numPixels);

    const refRgb = refDecode.rgb;
    const refIsDarkest = refIdx === 0;
    const refIsBrightest = refIdx === count - 1;

    for (let i = 0; i < numPixels; i++) {
      const idx = i * 3;
      const r = refRgb[idx];
      const g = refRgb[idx + 1];
      const b = refRgb[idx + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const maxCh = r > g ? (r > b ? r : b) : g > b ? g : b;
      const w = snrWeight(maxCh, lum, 1.0, refIsDarkest, refIsBrightest);

      refLum[i] = lum;
      hdrRgb[idx] = r * w;
      hdrRgb[idx + 1] = g * w;
      hdrRgb[idx + 2] = b * w;
      hdrWeight[i] = w;
    }

    // Free reference RGB (145 MB) & raw buffer immediately
    refDecode = null;
    refItem.buffer = null;

    const cx = fullW * 0.5;
    const cy = fullH * 0.5;
    const sample = new Float32Array(3);
    const refPatchData = refPatch.data;
    const patchW = refPatch.width;
    const patchH = refPatch.height;
    let mergedDone = 1;

    for (let i = 0; i < count; i++) {
      if (i === refIdx) continue;
      mergedDone++;
      const pct = 50 + Math.round((mergedDone / count) * 35);
      postProgress(pct, `Merging bracket ${mergedDone}/${count}...`);

      const it = items[i];
      const t = transforms[i];
      const decoded = decodeFullLinear(wlibraw, it, false);
      it.buffer = null;

      const exifRatio = Math.pow(2, it.evRel);
      const empRatio = estimateEmpiricalRatio(refLum, decoded.rgb, fullW, fullH, t);
      const ratio =
        empRatio && Math.abs(Math.log2(empRatio / exifRatio)) > 0.35 ? empRatio : exifRatio;
      const invRatio = 1 / ratio;
      const ratioSq = ratio * ratio;

      postLog(
        `Bracket ${i + 1} (${it.evRel >= 0 ? '+' : ''}${it.evRel.toFixed(2)} EV): shift (${t.tx.toFixed(1)}, ${t.ty.toFixed(1)})px, rot ${((t.theta * 180) / Math.PI).toFixed(2)}°, gain ${ratio.toFixed(2)}x`
      );

      const movPatch = buildHalfLumPatch(decoded.rgb, fullW, fullH);
      const movPatchData = movPatch.data;
      const cos = Math.cos(t.theta);
      const sin = Math.sin(t.theta);
      const isDarkest = i === 0;
      const isBrightest = i === count - 1;
      const movRgb = decoded.rgb;

      for (let y = crop.y; y < crop.y + crop.height; y++) {
        const v = y - cy;
        const rowOffset = y * fullW;
        const pyRow = Math.min(patchH - 1, y >> 1) * patchW;

        for (let x = crop.x; x < crop.x + crop.width; x++) {
          const u = x - cx;
          const xp = cos * u - sin * v + cx + t.tx;
          const yp = sin * u + cos * v + cy + t.ty;

          if (!sampleLinearBilinear(movRgb, fullW, fullH, xp, yp, sample)) continue;

          const sr = sample[0];
          const sg = sample[1];
          const sb = sample[2];
          const mLum = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
          const maxCh = sr > sg ? (sr > sb ? sr : sb) : sg > sb ? sg : sb;

          let w = snrWeight(maxCh, mLum, ratioSq, isDarkest, isBrightest);
          if (w <= 0) continue;

          const pIdx = rowOffset + x;
          const rLum = refLum[pIdx];

          // Neighborhood patch de-ghosting: suppresses real motion (clouds/branches/cars)
          // while keeping random sensor noise intact
          if (rLum > 0.025 && rLum < 0.82) {
            const refP = refPatchData[pyRow + Math.min(patchW - 1, x >> 1)];
            const mpx = Math.max(0, Math.min(patchW - 1, (xp * 0.5) | 0));
            const mpy = Math.max(0, Math.min(patchH - 1, (yp * 0.5) | 0));
            const movP = movPatchData[mpy * patchW + mpx] * invRatio;
            const patchDiff = Math.abs(movP - refP) / (refP + 0.035);
            if (patchDiff > 0.35) {
              w *= Math.exp(-4.0 * (patchDiff - 0.35));
            }
          }

          const idx = pIdx * 3;
          hdrRgb[idx] += sr * invRatio * w;
          hdrRgb[idx + 1] += sg * invRatio * w;
          hdrRgb[idx + 2] += sb * invRatio * w;
          hdrWeight[pIdx] += w;
        }
      }
    }

    // PASS 4: Normalize & Crop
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

    state.hdrRgb = finalHdr;
    state.width = cw;
    state.height = ch;
    state.refMeta = refItem.meta;
    state.refLensTags = refLensTags;
    state.gainCtx = gainCtx;

    const preview = buildPreviewHdr(finalHdr, cw, ch, 1000);
    state.previewHdr = preview.data;
    state.previewW = preview.width;
    state.previewH = preview.height;

    const rgba = toneMapBuffer(
      state.previewHdr,
      state.previewW,
      state.previewH,
      initialParams,
      state.gainCtx
    );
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
        origRgba: origPreviewRgba,
        summary,
        totalSec
      },
      [rgba.buffer, origPreviewRgba.buffer]
    );
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
}

function decodeFullLinear(wlibraw, item, logStats = false) {
  let fh = null;
  let ih = null;
  try {
    const bytes = new Uint8Array(item.buffer);
    fh = wlibraw.open(bytes);
    // Request 16-bit output with LibRaw highlight blend mode (highlight: 2)
    ih = fh.decode({
      halfSize: false,
      useCameraWb: true,
      outputBps: 16,
      noAutoBright: true,
      highlight: 2
    });
    const out = extractLinearRgb(ih);
    if (logStats) {
      postLog(`Full-res decode: ${out.width}×${out.height} (${out.bits}-bit linearized SNR pipeline).`);
    }
    return out;
  } finally {
    try { ih?.free?.(); } catch {}
    try { fh?.close?.(); } catch {}
  }
}

function handleRenderPreview(params) {
  if (!state.previewHdr) return;
  try {
    const t0 = performance.now();
    const rgba = toneMapBuffer(
      state.previewHdr,
      state.previewW,
      state.previewH,
      params,
      state.gainCtx
    );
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
    postProgress(92, `Rendering full ${state.width}×${state.height} Pro JPG...`);
    const rgba = toneMapBuffer(
      state.hdrRgb,
      state.width,
      state.height,
      params,
      state.gainCtx
    );
    const sec = ((performance.now() - t0) / 1000).toFixed(2);
    postLog(`Full-res Pro JPG tone-map completed in ${sec}s.`);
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

function handleExportDng() {
  if (!state.hdrRgb) return;
  try {
    const t0 = performance.now();
    postProgress(92, `Packing ${state.width}×${state.height} 16-bit Linear DNG...`);
    const { buffer, scale, baselineEv, hasOpcode3 } = encodeLinearDng(
      state.hdrRgb,
      state.width,
      state.height,
      state.refMeta || {},
      state.refLensTags
    );
    const sec = ((performance.now() - t0) / 1000).toFixed(2);
    postLog(
      `Packed 16-bit Linear DNG in ${sec}s (peak ${scale.toFixed(2)}x, BaselineExposure +${baselineEv.toFixed(2)} EV, OpcodeList3=${hasOpcode3 ? 'copied' : 'none'}).`
    );
    self.postMessage(
      {
        type: 'dngReady',
        buffer
      },
      [buffer]
    );
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
}
