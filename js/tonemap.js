/**
 * Tone-Mapping Engine for Drone HDR Merge
 * 1. Edge-Aware Fast Guided Filter in Log-Luminance (halo-free local compression + black-point anchor)
 * 2. Global ACES Filmic (fast global curve comparison)
 */

export function buildPreviewHdr(hdrRgb, width, height, maxDim = 1000) {
  const scale = Math.min(1, maxDim / Math.max(width, height));
  const pw = Math.max(64, Math.round(width * scale));
  const ph = Math.max(64, Math.round(height * scale));
  const out = new Float32Array(pw * ph * 3);

  const xRatio = width / pw;
  const yRatio = height / ph;

  for (let y = 0; y < ph; y++) {
    const sy0 = Math.floor(y * yRatio);
    const sy1 = Math.min(height, Math.max(sy0 + 1, Math.floor((y + 1) * yRatio)));
    for (let x = 0; x < pw; x++) {
      const sx0 = Math.floor(x * xRatio);
      const sx1 = Math.min(width, Math.max(sx0 + 1, Math.floor((x + 1) * xRatio)));

      let r = 0, g = 0, b = 0, cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * width * 3;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = row + sx * 3;
          r += hdrRgb[i];
          g += hdrRgb[i + 1];
          b += hdrRgb[i + 2];
          cnt++;
        }
      }
      const o = (y * pw + x) * 3;
      const inv = cnt > 0 ? 1 / cnt : 0;
      out[o] = r * inv;
      out[o + 1] = g * inv;
      out[o + 2] = b * inv;
    }
  }

  return { data: out, width: pw, height: ph };
}

export function toneMapBuffer(hdrRgb, width, height, params) {
  const mode = params.mode || 'mertens';
  if (mode === 'aces') {
    return toneMapAcesFilmic(hdrRgb, width, height, params);
  }
  return toneMapGuidedEdgeAware(hdrRgb, width, height, params);
}

/* =========================================================================
 * Helpers: Color, Curves & Percentiles
 * ========================================================================= */

function linearToSrgb(x) {
  const c = x <= 0 ? 0 : x >= 1 ? 1 : x;
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function acesCurve(x) {
  const a = 2.51;
  const b = 0.03;
  const c = 2.43;
  const d = 0.59;
  const e = 0.14;
  const v = (x * (a * x + b)) / (x * (c * x + d) + e);
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * C1-continuous highlight roll-off: leaves blacks & midtones [0..0.55] untouched,
 * smoothly compresses highlights [0.55..inf) into [0.55..1.0).
 */
function softShoulder(x) {
  if (x <= 0) return 0;
  if (x <= 0.55) return x;
  const t = (x - 0.55) / 0.45;
  return 0.55 + 0.45 * (t / (1 + t));
}

function computePercentiles(arr, lowFrac, highFrac) {
  let minV = Infinity;
  let maxV = -Infinity;
  const step = Math.max(1, Math.floor(arr.length / 60000));
  for (let i = 0; i < arr.length; i += step) {
    const v = arr[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  if (!(maxV > minV)) return { low: minV, high: minV + 1 };

  const BINS = 512;
  const hist = new Uint32Array(BINS);
  const scale = (BINS - 1) / (maxV - minV);
  let total = 0;

  for (let i = 0; i < arr.length; i
