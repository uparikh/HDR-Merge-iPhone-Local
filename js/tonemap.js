/**
 * Tone-Mapping Engine for Drone HDR Merge
 * 1. ACES Filmic (fast global curve + shadow/highlight lift + vibrance)
 * 2. Streaming Luminance Mertens Exposure Fusion (5-level Laplacian/Gaussian pyramid)
 */

/**
 * Builds a fast ~1MP cropped HDR proxy for real-time slider previews.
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

/**
 * Tone-maps a linear Float32 RGB HDR buffer into an 8-bit sRGB RGBA Uint8ClampedArray.
 * params: { mode: 'aces' | 'mertens', exposure, highlights, shadows, contrast, vibrance }
 */
export function toneMapBuffer(hdrRgb, width, height, params) {
  const mode = params.mode || 'mertens';
  if (mode === 'mertens') {
    return toneMapMertensLuminance(hdrRgb, width, height, params);
  }
  return toneMapAcesFilmic(hdrRgb, width, height, params);
}

/* =========================================================================
 * Helpers: Color & Curves
 * ========================================================================= */

function linearToSrgb(x) {
  const c = x <= 0 ? 0 : x >= 1 ? 1 : x;
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function acesCurve(x) {
  // Narkowicz ACES Filmic approximation
  const a = 2.51;
  const b = 0.03;
  const c = 2.43;
  const d = 0.59;
  const e = 0.14;
  const v = (x * (a * x + b)) / (x * (c * x + d) + e);
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function applyContrastAndVibrance(r, g, b, contrast, vibrance) {
  // Contrast: S-curve around 0.5 in sRGB space
  if (contrast !== 0) {
    const k = 1 + contrast / 65; // -50..50 -> ~0.23..1.77
    r = (r - 0.5) * k + 0.5;
    g = (g - 0.5) * k + 0.5;
    b = (b - 0.5) * k + 0.5;
  }

  // Vibrance: boosts muted colors more than already-saturated ones
  if (vibrance !== 0) {
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 1e-5 ? (maxC - minC) / maxC : 0;
    const avg = (r + g + b) / 3;
    const amt = (vibrance / 100) * (1 - sat * 0.75);
    r += (r - avg) * amt;
    g += (g - avg) * amt;
    b += (b - avg) * amt;
  }

  return [
    r < 0 ? 0 : r > 1 ? 1 : r,
    g < 0 ? 0 : g > 1 ? 1 : g,
    b < 0 ? 0 : b > 1 ? 1 : b
  ];
}

/* =========================================================================
 * Mode 1: Global ACES Filmic
 * ========================================================================= */

function toneMapAcesFilmic(hdrRgb, width, height, params) {
  const n = width * height;
  const rgba = new Uint8ClampedArray(n * 4);

  const expMult = Math.pow(2, params.exposure || 0);
  const shAmt = (params.shadows || 0) / 100;     // -1..1
  const hiAmt = (params.highlights || 0) / 100;  // -1..1
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    let r = Math.max(0, hdrRgb[idx] * expMult);
    let g = Math.max(0, hdrRgb[idx + 1] * expMult);
    let b = Math.max(0, hdrRgb[idx + 2] * expMult);

    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

    // Soft shadow lift & highlight recovery in linear space
    if (lum > 1e-6 && (shAmt !== 0 || hiAmt !== 0)) {
      const shMask = Math.exp(-lum * 3.5);
      const hiMask = lum / (lum + 0.6);
      const gain = Math.pow(2, shAmt * 1.4 * shMask + hiAmt * 1.2 * hiMask);
      r *= gain;
      g *= gain;
      b *= gain;
    }

    // Apply ACES curve and convert to sRGB
    r = linearToSrgb(acesCurve(r));
    g = linearToSrgb(acesCurve(g));
    b = linearToSrgb(acesCurve(b));

    const [fr, fg, fb] = applyContrastAndVibrance(r, g, b, contrast, vibrance);
    const o = i * 4;
    rgba[o] = (fr * 255 + 0.5) | 0;
    rgba[o + 1] = (fg * 255 + 0.5) | 0;
    rgba[o + 2] = (fb * 255 + 0.5) | 0;
    rgba[o + 3] = 255;
  }

  return rgba;
}

/* =========================================================================
 * Mode 2: Streaming Luminance Mertens Exposure Fusion
 * ========================================================================= */

function toneMapMertensLuminance(hdrRgb, width, height, params) {
  const n = width * height;
  const expBase = params.exposure || 0;
  const shAmt = (params.shadows || 0) / 100;     // -1..1
  const hiAmt = (params.highlights || 0) / 100;  // -1..1
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  // 3 synthetic exposure stops derived from the merged HDR buffer
  // Highlights slider pulls down the dark stop; Shadows slider lifts the bright stop
  const stops = [
    expBase - 1.8 + hiAmt * 0.9,
    expBase,
    expBase + 1.8 + shAmt * 1.1
  ];
  // Weight bias per stop so Shadows/Highlights sliders have strong, intuitive effect
  const stopGain = [
    Math.max(0.15, 1.0 - hiAmt * 0.75),
    1.0,
    Math.max(0.15, 1.0 + shAmt * 0.85)
  ];

  // Determine pyramid depth (stop around ~32px minimum dimension)
  const minDim = Math.min(width, height);
  const levels = Math.max(3, Math.min(6, Math.floor(Math.log2(minDim)) - 4));

  // Precompute linear luminance once (48 MB at 12MP)
  const baseLum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    baseLum[i] = Math.max(
      0,
      0.2126 * hdrRgb[idx] + 0.7152 * hdrRgb[idx + 1] + 0.0722 * hdrRgb[idx + 2]
    );
  }

  // Pass 1: Compute per-pixel sum of weights across all 3 synthetic exposures
  // (Streaming: only 1 extra Float32Array of size n needed)
  const weightSum = new Float32Array(n);
  const tempExp = new Float32Array(n);
  const tempWeight = new Float32Array(n);

  for (let k = 0; k < stops.length; k++) {
    buildSyntheticExposureAndWeight(baseLum, width, height, stops[k], stopGain[k], tempExp, tempWeight);
    for (let i = 0; i < n; i++) {
      weightSum[i] += tempWeight[i];
    }
  }

  // Allocate blended Laplacian pyramid accumulator
  const blendedPyr = allocatePyramid(width, height, levels);

  // Pass 2: Stream one synthetic exposure at a time into the blended pyramid
  for (let k = 0; k < stops.length; k++) {
    buildSyntheticExposureAndWeight(baseLum, width, height, stops[k], stopGain[k], tempExp, tempWeight);

    // Normalize weights so they sum to 1 at every pixel
    for (let i = 0; i < n; i++) {
      tempWeight[i] = weightSum[i] > 1e-6 ? tempWeight[i] / weightSum[i] : 1 / stops.length;
    }

    // Build Gaussian pyramid of normalized weight & Laplacian pyramid of exposure
    const gWeight = buildGaussianPyramid(tempWeight, width, height, levels);
    const lExp = buildLaplacianPyramid(tempExp, width, height, levels);

    // Accumulate: blended[lvl] += lExp[lvl] * gWeight[lvl]
    for (let lvl = 0; lvl < levels; lvl++) {
      const bArr = blendedPyr[lvl].data;
      const eArr = lExp[lvl].data;
      const wArr = gWeight[lvl].data;
      for (let i = 0; i < bArr.length; i++) {
        bArr[i] += eArr[i] * wArr[i];
      }
    }
  }

  // Collapse blended pyramid to final fused display luminance [0..1]
  const fusedLum = collapseLaplacianPyramid(blendedPyr);

  // Recombine fused luminance with original linear RGB chromaticity
  const rgba = new Uint8ClampedArray(n * 4);
  const expMult = Math.pow(2, expBase);

  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    const lum = baseLum[i] * expMult;
    const fLum = fusedLum[i] < 0 ? 0 : fusedLum[i] > 1 ? 1 : fusedLum[i];

    let r, g, b;
    if (lum > 1e-6) {
      // Convert fused sRGB-like luminance back to linear ratio with gentle saturation preservation
      const rLin = Math.max(0, hdrRgb[idx] * expMult);
      const gLin = Math.max(0, hdrRgb[idx + 1] * expMult);
      const bLin = Math.max(0, hdrRgb[idx + 2] * expMult);

      // Chroma ratios relative to luminance (pow 0.85 avoids over-saturating lifted shadows)
      const invLum = 1 / lum;
      const cr = Math.pow(Math.max(0, rLin * invLum), 0.85);
      const cg = Math.pow(Math.max(0, gLin * invLum), 0.85);
      const cb = Math.pow(Math.max(0, bLin * invLum), 0.85);

      r = fLum * cr;
      g = fLum * cg;
      b = fLum * cb;
    } else {
      r = fLum;
      g = fLum;
      b = fLum;
    }

    const [fr, fg, fb] = applyContrastAndVibrance(r, g, b, contrast, vibrance);
    const o = i * 4;
    rgba[o] = (fr * 255 + 0.5) | 0;
    rgba[o + 1] = (fg * 255 + 0.5) | 0;
    rgba[o + 2] = (fb * 255 + 0.5) | 0;
    rgba[o + 3] = 255;
  }

  return rgba;
}

function buildSyntheticExposureAndWeight(baseLum, width, height, evStop, gain, outExp, outWeight) {
  const mult = Math.pow(2, evStop);
  const n = width * height;

  // 1. Exposure-shifted luminance mapped through sRGB gamma (clipped 0..1 like a real exposure)
  for (let i = 0; i < n; i++) {
    const v = baseLum[i] * mult;
    outExp[i] = linearToSrgb(v);
  }

  // 2. Mertens quality weight: well-exposedness * (local contrast + floor)
  const invTwoSigma2 = 1 / (2 * 0.2 * 0.2); // sigma = 0.2
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const rowUp = Math.max(0, y - 1) * width;
    const rowDn = Math.min(height - 1, y + 1) * width;

    for (let x = 0; x < width; x++) {
      const i = row + x;
      const v = outExp[i];
      const diff = v - 0.5;
      const wellExposed = Math.exp(-diff * diff * invTwoSigma2);

      // 4-neighbor Laplacian edge magnitude (local contrast)
      const left = x > 0 ? outExp[i - 1] : v;
      const right = x < width - 1 ? outExp[i + 1] : v;
      const lap = Math.abs(4 * v - left - right - outExp[rowUp + x] - outExp[rowDn + x]);

      outWeight[i] = wellExposed * (0.15 + lap) * gain + 1e-6;
    }
  }
}

/* =========================================================================
 * Fast Separable 1-Channel Pyramid Ops (Box/Tent 5-tap style)
 * ========================================================================= */

function allocatePyramid(width, height, levels) {
  const pyr = [];
  let w = width;
  let h = height;
  for (let lvl = 0; lvl < levels; lvl++) {
    pyr.push({ data: new Float32Array(w * h), width: w, height: h });
    w = Math.max(1, (w + 1) >> 1);
    h = Math.max(1, (h + 1) >> 1);
  }
  return pyr;
}

function downsampleBlur(src, w, h) {
  const dw = Math.max(1, (w + 1) >> 1);
  const dh = Math.max(1, (h + 1) >> 1);
  const dst = new Float32Array(dw * dh);

  for (let y = 0; y < dh; y++) {
    const sy = y * 2;
    const y0 = Math.max(0, sy - 1) * w;
    const y1 = Math.min(h - 1, sy) * w;
    const y2 = Math.min(h - 1, sy + 1) * w;

    for (let x = 0; x < dw; x++) {
      const sx = x * 2;
      const x0 = Math.max(0, sx - 1);
      const x1 = Math.min(w - 1, sx);
      const x2 = Math.min(w - 1, sx + 1);

      // 3x3 Gaussian-like kernel [1 2 1; 2 4 2; 1 2 1] / 16
      dst[y * dw + x] =
        (src[y0 + x0] + 2 * src[y0 + x1] + src[y0 + x2] +
          2 * src[y1 + x0] + 4 * src[y1 + x1] + 2 * src[y1 + x2] +
          src[y2 + x0] + 2 * src[y2 + x1] + src[y2 + x2]) *
        0.0625;
    }
  }
  return { data: dst, width: dw, height: dh };
}

function upsampleAddOrSub(src, sw, sh, dst, dw, dh, sign) {
  for (let y = 0; y < dh; y++) {
    const fy = y * 0.5;
    const y0 = Math.min(sh - 1, Math.floor(fy));
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = fy - y0;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const outRow = y * dw;

    for (let x = 0; x < dw; x++) {
      const fx = x * 0.5;
      const x0 = Math.min(sw - 1, Math.floor(fx));
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = fx - x0;

      const top = src[r0 + x0] + wx * (src[r0 + x1] - src[r0 + x0]);
      const bot = src[r1 + x0] + wx * (src[r1 + x1] - src[r1 + x0]);
      const val = top + wy * (bot - top);

      dst[outRow + x] += sign * val;
    }
  }
}

function buildGaussianPyramid(src, width, height, levels) {
  const pyr = [{ data: new Float32Array(src), width, height }];
  for (let lvl = 1; lvl < levels; lvl++) {
    const prev = pyr[lvl - 1];
    pyr.push(downsampleBlur(prev.data, prev.width, prev.height));
  }
  return pyr;
}

function buildLaplacianPyramid(src, width, height, levels) {
  const gPyr = buildGaussianPyramid(src, width, height, levels);
  const lPyr = [];
  for (let lvl = 0; lvl < levels - 1; lvl++) {
    const cur = gPyr[lvl];
    const next = gPyr[lvl + 1];
    const diff = new Float32Array(cur.data);
    upsampleAddOrSub(next.data, next.width, next.height, diff, cur.width, cur.height, -1);
    lPyr.push({ data: diff, width: cur.width, height: cur.height });
  }
  // Coarsest level stays as base Gaussian residual
  lPyr.push(gPyr[levels - 1]);
  return lPyr;
}

function collapseLaplacianPyramid(lPyr) {
  let cur = lPyr[lPyr.length - 1];
  for (let lvl = lPyr.length - 2; lvl >= 0; lvl--) {
    const target = lPyr[lvl];
    const acc = new Float32Array(target.data);
    upsampleAddOrSub(cur.data, cur.width, cur.height, acc, target.width, target.height, 1);
    cur = { data: acc, width: target.width, height: target.height };
  }
  return cur.data;
}
