/**
 * Tone-Mapping Engine for Drone HDR Merge (Fix #3)
 * 1. Edge-Aware Fast Guided Filter + Concave HDR Curve + Filmic Color Roll-Off
 * 2. Global ACES Filmic (comparison mode)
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
  return toneMapGuidedFilmic(hdrRgb, width, height, params);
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
 * Smooth highlight compression above knee = 0.65:
 * Keeps blacks and midtones completely linear, rolls bright sky/sun smoothly toward 1.0.
 */
function rollOffLuminance(x) {
  if (x <= 0) return 0;
  const knee = 0.65;
  if (x <= knee) return x;
  const t = (x - knee) / (1 - knee);
  return knee + (1 - knee) * (t / (1 + t));
}

/**
 * Smooth filmic S-curve in sRGB [0..1] space: adds crisp black anchor & midtone pop
 * without hard clipping highlights or shadows.
 */
function filmicSCurve(x, strength) {
  const c = x < 0 ? 0 : x > 1 ? 1 : x;
  if (strength === 0) return c;
  // Smoothstep blend: 3c^2 - 2c^3 has zero slope at 0 and 1, steeper midtones
  const s = c * c * (3 - 2 * c);
  return c + (s - c) * strength;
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

  for (let i = 0; i < arr.length; i += step) {
    const b = Math.max(0, Math.min(BINS - 1, ((arr[i] - minV) * scale) | 0));
    hist[b]++;
    total++;
  }

  const lowTarget = total * lowFrac;
  const highTarget = total * highFrac;
  let acc = 0;
  let low = minV;
  let high = maxV;
  let foundLow = false;

  for (let b = 0; b < BINS; b++) {
    acc += hist[b];
    if (!foundLow && acc >= lowTarget) {
      low = minV + (b / (BINS - 1)) * (maxV - minV);
      foundLow = true;
    }
    if (acc >= highTarget) {
      high = minV + (b / (BINS - 1)) * (maxV - minV);
      break;
    }
  }
  return { low, high };
}

/**
 * Applies filmic contrast S-curve + perceptual vibrance (protects already-vivid colors
 * while lifting muted foliage greens and sky blues).
 */
function finishColor(r, g, b, contrast, vibrance) {
  // Subtle baseline filmic S-curve (0.22) + user contrast slider
  const sStrength = Math.max(-0.4, Math.min(0.85, 0.22 + (contrast / 100) * 0.85));
  r = filmicSCurve(r, sStrength);
  g = filmicSCurve(g, sStrength);
  b = filmicSCurve(b, sStrength);

  // Baseline vibrance boost (+18%) to compensate for raw camera matrix neutrality + user slider
  const vibTotal = 0.18 + (vibrance / 100) * 0.9;
  if (Math.abs(vibTotal) > 1e-4) {
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 1e-5 ? (maxC - minC) / maxC : 0;
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const amt = vibTotal * (1 - sat * 0.65);
    r = lum + (r - lum) * (1 + amt);
    g = lum + (g - lum) * (1 + amt);
    b = lum + (b - lum) * (1 + amt);
  }

  return [
    r < 0 ? 0 : r > 1 ? 1 : r,
    g < 0 ? 0 : g > 1 ? 1 : g,
    b < 0 ? 0 : b > 1 ? 1 : b
  ];
}

/* =========================================================================
 * Mode 1 (Default): Edge-Aware Fast Guided Filter + Filmic HDR Curve
 * ========================================================================= */

function toneMapGuidedFilmic(hdrRgb, width, height, params) {
  const n = width * height;
  const expEv = params.exposure || 0;
  const shAmt = (params.shadows || 0) / 100;     // -1..1
  const hiAmt = (params.highlights || 0) / 100;  // -1..1
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  // 1. Compute linear luminance & log10(luminance)
  const baseLum = new Float32Array(n);
  const logLum = new Float32Array(n);
  const LOG10_E = Math.LOG10E;

  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    const lum = Math.max(
      1e-5,
      0.2126 * hdrRgb[idx] + 0.7152 * hdrRgb[idx + 1] + 0.0722 * hdrRgb[idx + 2]
    );
    baseLum[i] = lum;
    logLum[i] = Math.log(lum) * LOG10_E;
  }

  // 2. Fast Guided Filter for halo-free Base/Detail split
  const subFactor = Math.max(1, Math.min(4, Math.round(Math.max(width, height) / 500)));
  const fullRadius = Math.max(16, Math.round(Math.min(width, height) * 0.045));
  const subRadius = Math.max(4, Math.round(fullRadius / subFactor));
  const eps = 0.014;

  const { meanA, meanB, sw, sh } = computeFastGuidedCoeffs(logLum, width, height, subFactor, subRadius, eps);

  // 3. Robust 1%..99.5% base-layer anchoring
  const baseSample = new Float32Array(sw * sh);
  for (let sy = 0; sy < sh; sy++) {
    const fy = Math.min(height - 1, Math.round((sy + 0.5) * (height / sh) - 0.5));
    const sRow = sy * sw;
    const fRow = fy * width;
    for (let sx = 0; sx < sw; sx++) {
      const fx = Math.min(width - 1, Math.round((sx + 0.5) * (width / sw) - 0.5));
      const si = sRow + sx;
      baseSample[si] = meanA[si] * logLum[fRow + fx] + meanB[si];
    }
  }

  const { low: bLow, high: bHigh } = computePercentiles(baseSample, 0.01, 0.995);
  const span = Math.max(0.45, bHigh - bLow);

  // Target display log10 range:
  //   -1.95 (~0.011 linear -> rich black floor) to +0.10 (~1.26 linear -> smooth shoulder)
  const targetLow = -1.95;
  const targetHigh = 0.10;
  const targetSpan = targetHigh - targetLow;
  const expShiftLog10 = expEv * 0.30103;
  const detailGain = 1.25; // Crisp rock, foliage, and cloud micro-contrast

  // 4. Reconstruct compressed HDR luminance & preserve full linear RGB chromaticity
  const rgba = new Uint8ClampedArray(n * 4);
  const invScaleX = sw / width;
  const invScaleY = sh / height;

  for (let y = 0; y < height; y++) {
    const sy = Math.max(0, Math.min(sh - 1, (y + 0.5) * invScaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = sy - y0;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const row = y * width;

    for (let x = 0; x < width; x++) {
      const sx = Math.max(0, Math.min(sw - 1, (x + 0.5) * invScaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = sx - x0;

      const i00 = r0 + x0;
      const i10 = r0 + x1;
      const i01 = r1 + x0;
      const i11 = r1 + x1;

      const a =
        (meanA[i00] + wx * (meanA[i10] - meanA[i00])) * (1 - wy) +
        (meanA[i01] + wx * (meanA[i11] - meanA[i01])) * wy;
      const b =
        (meanB[i00] + wx * (meanB[i10] - meanB[i00])) * (1 - wy) +
        (meanB[i01] + wx * (meanB[i11] - meanB[i01])) * wy;

      const pIdx = row + x;
      const L = logLum[pIdx];
      const base = a * L + b;
      const detail = L - base;

      // Normalized position u in [0..1]
      const uRaw = (base - bLow) / span;
      const u = uRaw < 0 ? 0 : uRaw > 1 ? 1 : uRaw;

      // Concave HDR shadow-lift curve (u^0.72) lifts dark cliffs/trees naturally into
      // midtones while keeping u=0 anchored to deep black and u=1 held in highlights
      const uShaped = uRaw <= 0 ? uRaw : uRaw >= 1 ? uRaw : Math.pow(u, 0.72);
      let baseOut = targetLow + uShaped * targetSpan;

      // User Shadows & Highlights sliders
      if (shAmt !== 0) {
        const shWeight = (1 - u) * (1 - u);
        baseOut += shAmt * 0.65 * shWeight;
      }
      if (hiAmt !== 0) {
        const hiWeight = u * u;
        baseOut += hiAmt * 0.65 * hiWeight;
      }

      const logOut = baseOut + detail * detailGain + expShiftLog10;
      const lumOut = rollOffLuminance(Math.pow(10, logOut));

      // Scale original linear RGB by luminance gain (100% chroma preservation, no 0.78 washout)
      const idx = pIdx * 3;
      const gain = lumOut / baseLum[pIdx];
      let sr = hdrRgb[idx] * gain;
      let sg = hdrRgb[idx + 1] * gain;
      let sb = hdrRgb[idx + 2] * gain;

      // Highlight-preserving gamut roll-off: only desaturate channels that actually exceed 1.0
      const maxCh = Math.max(sr, sg, sb);
      if (maxCh > 1.0) {
        const excess = maxCh - 1.0;
        const blend = excess / (excess + 0.6); // gentle path to white only at sun core
        const invMax = 1 / maxCh;
        sr = sr * invMax * (1 - blend) + blend;
        sg = sg * invMax * (1 - blend) + blend;
        sb = sb * invMax * (1 - blend) + blend;
      }

      const r = linearToSrgb(sr);
      const g = linearToSrgb(sg);
      const bl = linearToSrgb(sb);

      const [fr, fg, fb] = finishColor(r, g, b, contrast, vibrance);
      const o = pIdx * 4;
      rgba[o] = (fr * 255 + 0.5) | 0;
      rgba[o + 1] = (fg * 255 + 0.5) | 0;
      rgba[o + 2] = (fb * 255 + 0.5) | 0;
      rgba[o + 3] = 255;
    }
  }

  return rgba;
}

/* =========================================================================
 * Fast Guided Filter Core (Separable O(N) Box Filters)
 * ========================================================================= */

function computeFastGuidedCoeffs(logLum, width, height, subFactor, radius, eps) {
  const sw = Math.max(32, Math.round(width / subFactor));
  const sh = Math.max(32, Math.round(height / subFactor));
  const sn = sw * sh;

  const I = new Float32Array(sn);
  const xRatio = width / sw;
  const yRatio = height / sh;

  for (let y = 0; y < sh; y++) {
    const sy0 = Math.floor(y * yRatio);
    const sy1 = Math.min(height, Math.max(sy0 + 1, Math.floor((y + 1) * yRatio)));
    for (let x = 0; x < sw; x++) {
      const sx0 = Math.floor(x * xRatio);
      const sx1 = Math.min(width, Math.max(sx0 + 1, Math.floor((x + 1) * xRatio)));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * width;
        for (let sx = sx0; sx < sx1; sx++) {
          sum += logLum[row + sx];
          cnt++;
        }
      }
      I[y * sw + x] = cnt > 0 ? sum / cnt : 0;
    }
  }

  const II = new Float32Array(sn);
  for (let i = 0; i < sn; i++) II[i] = I[i] * I[i];

  const tmp = new Float32Array(sn);
  const meanI = new Float32Array(sn);
  const meanII = new Float32Array(sn);

  boxFilter2D(I, meanI, tmp, sw, sh, radius);
  boxFilter2D(II, meanII, tmp, sw, sh, radius);

  const a = new Float32Array(sn);
  const b = new Float32Array(sn);
  for (let i = 0; i < sn; i++) {
    const varI = Math.max(0, meanII[i] - meanI[i] * meanI[i]);
    const ai = varI / (varI + eps);
    a[i] = ai;
    b[i] = meanI[i] * (1 - ai);
  }

  const meanA = new Float32Array(sn);
  const meanB = new Float32Array(sn);
  boxFilter2D(a, meanA, tmp, sw, sh, radius);
  boxFilter2D(b, meanB, tmp, sw, sh, radius);

  return { meanA, meanB, sw, sh };
}

function boxFilter2D(src, dst, tmp, w, h, r) {
  const inv = 1 / (2 * r + 1);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      const cx = k < 0 ? 0 : k >= w ? w - 1 : k;
      sum += src[row + cx];
    }
    tmp[row] = sum * inv;
    for (let x = 1; x < w; x++) {
      const addX = x + r >= w ? w - 1 : x + r;
      const subX = x - r - 1 < 0 ? 0 : x - r - 1;
      sum += src[row + addX] - src[row + subX];
      tmp[row + x] = sum * inv;
    }
  }

  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let k = -r; k <= r; k++) {
      const cy = k < 0 ? 0 : k >= h ? h - 1 : k;
      sum += tmp[cy * w + x];
    }
    dst[x] = sum * inv;
    for (let y = 1; y < h; y++) {
      const addY = y + r >= h ? h - 1 : y + r;
      const subY = y - r - 1 < 0 ? 0 : y - r - 1;
      sum += tmp[addY * w + x] - tmp[subY * w + x];
      dst[y * w + x] = sum * inv;
    }
  }
}

/* =========================================================================
 * Mode 2: Global ACES Filmic
 * ========================================================================= */

function toneMapAcesFilmic(hdrRgb, width, height, params) {
  const n = width * height;
  const rgba = new Uint8ClampedArray(n * 4);

  const expMult = Math.pow(2, (params.exposure || 0) + 0.8);
  const shAmt = (params.shadows || 0) / 100;
  const hiAmt = (params.highlights || 0) / 100;
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    let r = Math.max(0, hdrRgb[idx] * expMult);
    let g = Math.max(0, hdrRgb[idx + 1] * expMult);
    let b = Math.max(0, hdrRgb[idx + 2] * expMult);

    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

    if (lum > 1e-6 && (shAmt !== 0 || hiAmt !== 0)) {
      const shMask = Math.exp(-lum * 3.0);
      const hiMask = lum / (lum + 0.5);
      const gain = Math.pow(2, shAmt * 2.0 * shMask + hiAmt * 1.4 * hiMask);
      r *= gain;
      g *= gain;
      b *= gain;
    }

    r = linearToSrgb(acesCurve(r));
    g = linearToSrgb(acesCurve(g));
    b = linearToSrgb(acesCurve(b));

    const [fr, fg, fb] = finishColor(r, g, b, contrast, vibrance);
    const o = i * 4;
    rgba[o] = (fr * 255 + 0.5) | 0;
    rgba[o + 1] = (fg * 255 + 0.5) | 0;
    rgba[o + 2] = (fb * 255 + 0.5) | 0;
    rgba[o + 3] = 255;
  }

  return rgba;
}
