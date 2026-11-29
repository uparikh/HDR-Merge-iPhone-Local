/**
 * Pro Tone-Mapping & Color Science Engine (Milestone 4)
 * - OpcodeList3 GainMap vignette correction (applied to JPGs only; DNG keeps raw pixels)
 * - Two-Scale Fast Guided Filter (Macro HDR compression + Local Clarity)
 * - Guided Dark Channel Prior Dehaze (cuts sunset lens flare & haze cleanly)
 * - AgX Filmic Display Transform (smooth golden sunset roll-off, no hue twisting)
 * - Half-Res YCbCr Shadow Chroma Denoise (removes shadow color blotches without softening detail)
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
 * Builds a pixel-aligned Before/After preview of the single middle reference bracket.
 */
export function buildOriginalPreviewRgba(refRgb, fullW, fullH, crop, pw, ph, gainCtx) {
  const rgba = new Uint8ClampedArray(pw * ph * 4);
  const xRatio = crop.width / pw;
  const yRatio = crop.height / ph;
  const g3 = new Float32Array(3);

  for (let y = 0; y < ph; y++) {
    const sy0 = crop.y + Math.floor(y * yRatio);
    const sy1 = Math.min(fullH, Math.max(sy0 + 1, crop.y + Math.floor((y + 1) * yRatio)));
    for (let x = 0; x < pw; x++) {
      const sx0 = crop.x + Math.floor(x * xRatio);
      const sx1 = Math.min(fullW, Math.max(sx0 + 1, crop.x + Math.floor((x + 1) * xRatio)));

      let r = 0, g = 0, b = 0, cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * fullW * 3;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = row + sx * 3;
          r += refRgb[i];
          g += refRgb[i + 1];
          b += refRgb[i + 2];
          cnt++;
        }
      }
      const inv = cnt > 0 ? 1 / cnt : 0;
      sampleGainMapRgb(gainCtx, x, y, pw, ph, g3);

      const o = (y * pw + x) * 4;
      rgba[o] = (linearToSrgb(r * inv * g3[0]) * 255 + 0.5) | 0;
      rgba[o + 1] = (linearToSrgb(g * inv * g3[1]) * 255 + 0.5) | 0;
      rgba[o + 2] = (linearToSrgb(b * inv * g3[2]) * 255 + 0.5) | 0;
      rgba[o + 3] = 255;
    }
  }

  return rgba;
}

export function toneMapBuffer(hdrRgb, width, height, params, gainCtx = null) {
  const mode = params.mode || 'agx';
  if (mode === 'aces') {
    return toneMapAcesFilmic(hdrRgb, width, height, params, gainCtx);
  }
  return toneMapProAgx(hdrRgb, width, height, params, gainCtx);
}

/* =========================================================================
 * GainMap Vignette Sampler (OpcodeList3 ID 9)
 * ========================================================================= */

function sampleGainMapRgb(gainCtx, x, y, width, height, out3) {
  out3[0] = 1.0;
  out3[1] = 1.0;
  out3[2] = 1.0;

  if (!gainCtx || !gainCtx.gainMaps || gainCtx.gainMaps.length === 0) return;

  const origX = gainCtx.cropX + ((x + 0.5) * gainCtx.cropW) / width;
  const origY = gainCtx.cropY + ((y + 0.5) * gainCtx.cropH) / height;
  const maps = gainCtx.gainMaps;

  for (let m = 0; m < maps.length; m++) {
    const gm = maps[m];
    const rectW = gm.right > gm.left ? gm.right - gm.left : gainCtx.fullW;
    const rectH = gm.bottom > gm.top ? gm.bottom - gm.top : gainCtx.fullH;
    const fx = (origX - gm.left) / rectW;
    const fy = (origY - gm.top) / rectH;

    let col = (fx - gm.mapOriginH) / gm.mapSpacingH;
    let row = (fy - gm.mapOriginV) / gm.mapSpacingV;

    const maxC = gm.mapPointsH - 1;
    const maxR = gm.mapPointsV - 1;
    if (col < 0) col = 0;
    else if (col > maxC) col = maxC;
    if (row < 0) row = 0;
    else if (row > maxR) row = maxR;

    const c0 = Math.floor(col);
    const r0 = Math.floor(row);
    const c1 = c0 < maxC ? c0 + 1 : maxC;
    const r1 = r0 < maxR ? r0 + 1 : maxR;
    const wc = col - c0;
    const wr = row - r0;

    const mp = gm.mapPlanes;
    const stride = gm.mapPointsH * mp;
    const i00 = r0 * stride + c0 * mp;
    const i10 = r0 * stride + c1 * mp;
    const i01 = r1 * stride + c0 * mp;
    const i11 = r1 * stride + c1 * mp;
    const gArr = gm.gains;

    const startCh = gm.plane;
    const endCh = Math.min(3, gm.plane + gm.planes);
    for (let ch = startCh; ch < endCh; ch++) {
      const pIdx = mp === 1 ? 0 : Math.min(mp - 1, ch - startCh);
      const top = gArr[i00 + pIdx] + wc * (gArr[i10 + pIdx] - gArr[i00 + pIdx]);
      const bot = gArr[i01 + pIdx] + wc * (gArr[i11 + pIdx] - gArr[i01 + pIdx]);
      out3[ch] *= top + wr * (bot - top);
    }
  }

  for (let ch = 0; ch < 3; ch++) {
    if (out3[ch] < 0.5) out3[ch] = 0.5;
    else if (out3[ch] > 4.0) out3[ch] = 4.0;
  }
}

/* =========================================================================
 * Color Science Helpers: AgX, ACES, Curves & Percentiles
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

function agxPoly(x) {
  return (
    (((((15.5 * x - 40.14) * x + 31.96) * x - 6.868) * x + 0.4298) * x + 0.1191) * x -
    0.00232
  );
}

const AGX_MIN_EV = -12.47393;
const AGX_INV_RANGE = 1 / 16.5;

/**
 * Blender 4.0 / Troy Sobotka analytical AgX transform:
 * Linear sRGB -> AgX Inset -> Log2 Sigmoid -> AgX Outset -> Display sRGB [0..1]
 */
function agxLinearToDisplay(r, g, b, out3) {
  const lr = r > 0 ? r : 0;
  const lg = g > 0 ? g : 0;
  const lb = b > 0 ? b : 0;

  // AgX Inset Matrix
  const ar = 0.842479062253094 * lr + 0.0784335999999992 * lg + 0.0792237451477643 * lb;
  const ag = 0.0423282422610123 * lr + 0.878468636469772 * lg + 0.0791661274605434 * lb;
  const ab = 0.0423756549057051 * lr + 0.0784336 * lg + 0.879142973793104 * lb;

  // Log2 encoding into [0..1]
  let xr = (Math.log2(ar > 1e-10 ? ar : 1e-10) - AGX_MIN_EV) * AGX_INV_RANGE;
  let xg = (Math.log2(ag > 1e-10 ? ag : 1e-10) - AGX_MIN_EV) * AGX_INV_RANGE;
  let xb = (Math.log2(ab > 1e-10 ? ab : 1e-10) - AGX_MIN_EV) * AGX_INV_RANGE;

  xr = xr < 0 ? 0 : xr > 1 ? 1 : xr;
  xg = xg < 0 ? 0 : xg > 1 ? 1 : xg;
  xb = xb < 0 ? 0 : xb > 1 ? 1 : xb;

  const pr = agxPoly(xr);
  const pg = agxPoly(xg);
  const pb = agxPoly(xb);

  // AgX Outset Matrix (outputs display-ready sRGB)
  const or = 1.19687900512017 * pr - 0.0980208811401368 * pg - 0.0990297440797205 * pb;
  const og = -0.0528968517574562 * pr + 1.15190312990417 * pg - 0.0989611768448433 * pb;
  const ob = -0.0529716355144438 * pr - 0.0980434501171241 * pg + 1.15107367264116 * pb;

  out3[0] = or < 0 ? 0 : or > 1 ? 1 : or;
  out3[1] = og < 0 ? 0 : og > 1 ? 1 : og;
  out3[2] = ob < 0 ? 0 : ob > 1 ? 1 : ob;
}

function filmicSCurve(x, strength) {
  const c = x < 0 ? 0 : x > 1 ? 1 : x;
  if (strength === 0) return c;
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

function finishColorInPlace(rgb3, contrast, vibrance) {
  const sStrength = Math.max(-0.4, Math.min(0.85, 0.14 + (contrast / 100) * 0.85));
  let r = filmicSCurve(rgb3[0], sStrength);
  let g = filmicSCurve(rgb3[1], sStrength);
  let b = filmicSCurve(rgb3[2], sStrength);

  // AgX Punchy vibrance lift (+22% baseline + user slider)
  const vibTotal = 0.22 + (vibrance / 100) * 0.95;
  if (Math.abs(vibTotal) > 1e-4) {
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 1e-5 ? (maxC - minC) / maxC : 0;
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const amt = vibTotal * (1 - sat * 0.62);
    r = lum + (r - lum) * (1 + amt);
    g = lum + (g - lum) * (1 + amt);
    b = lum + (b - lum) * (1 + amt);
  }

  rgb3[0] = r < 0 ? 0 : r > 1 ? 1 : r;
  rgb3[1] = g < 0 ? 0 : g > 1 ? 1 : g;
  rgb3[2] = b < 0 ? 0 : b > 1 ? 1 : b;
}

/* =========================================================================
 * Mode 1 (Default): Pro HDR Engine (2-Scale Guided + Dehaze + AgX + Denoise)
 * ========================================================================= */

function toneMapProAgx(hdrRgb, width, height, params, gainCtx) {
  const n = width * height;
  const expEv = params.exposure || 0;
  const shAmt = (params.shadows || 0) / 100;
  const hiAmt = (params.highlights || 0) / 100;
  const blacksAmt = (params.blacks || 0) / 100;
  const whitesAmt = (params.whites || 0) / 100;
  const dehazeAmt = Math.max(0, Math.min(1, (params.dehaze || 0) / 100));
  const clarityAmt = (params.clarity || 0) / 100;
  const warmthAmt = (params.warmth || 0) / 100;
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  const wbR = 1 + 0.22 * warmthAmt;
  const wbB = 1 - 0.22 * warmthAmt;
  const hasGainMap = Boolean(gainCtx && gainCtx.gainMaps && gainCtx.gainMaps.length > 0);

  // 1. Compute vignette-corrected linear luminance & log10(luminance)
  const baseLum = new Float32Array(n);
  const logLum = new Float32Array(n);
  const LOG10_E = Math.LOG10E;
  const g3 = new Float32Array(3);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const pIdx = row + x;
      const idx = pIdx * 3;
      let r = hdrRgb[idx];
      let g = hdrRgb[idx + 1];
      let b = hdrRgb[idx + 2];
      if (hasGainMap) {
        sampleGainMapRgb(gainCtx, x, y, width, height, g3);
        r *= g3[0];
        g *= g3[1];
        b *= g3[2];
      }
      const lum = Math.max(1e-5, 0.2126 * r + 0.7152 * g + 0.0722 * b);
      baseLum[pIdx] = lum;
      logLum[pIdx] = Math.log(lum) * LOG10_E;
    }
  }

  // 2. Build subsampled guide (~500..1000px) & 2-scale Fast Guided Filter coefficients
  const subFactor = Math.max(1, Math.min(4, Math.round(Math.max(width, height) / 500)));
  const sw = Math.max(32, Math.round(width / subFactor));
  const sh = Math.max(32, Math.round(height / subFactor));
  const sn = sw * sh;

  const subI = new Float32Array(sn);
  const subR = dehazeAmt > 0.005 ? new Float32Array(sn) : null;
  const subG = dehazeAmt > 0.005 ? new Float32Array(sn) : null;
  const subB = dehazeAmt > 0.005 ? new Float32Array(sn) : null;

  const xRatio = width / sw;
  const yRatio = height / sh;

  for (let sy = 0; sy < sh; sy++) {
    const y0 = Math.floor(sy * yRatio);
    const y1 = Math.min(height, Math.max(y0 + 1, Math.floor((sy + 1) * yRatio)));
    const sRow = sy * sw;
    for (let sx = 0; sx < sw; sx++) {
      const x0 = Math.floor(sx * xRatio);
      const x1 = Math.min(width, Math.max(x0 + 1, Math.floor((sx + 1) * xRatio)));

      let lSum = 0;
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let cnt = 0;

      for (let fy = y0; fy < y1; fy++) {
        const fRow = fy * width;
        for (let fx = x0; fx < x1; fx++) {
          const p = fRow + fx;
          lSum += logLum[p];
          if (subR) {
            const c = p * 3;
            rSum += hdrRgb[c];
            gSum += hdrRgb[c + 1];
            bSum += hdrRgb[c + 2];
          }
          cnt++;
        }
      }

      const si = sRow + sx;
      const inv = cnt > 0 ? 1 / cnt : 0;
      subI[si] = lSum * inv;
      if (subR) {
        if (hasGainMap) {
          sampleGainMapRgb(gainCtx, (x0 + x1) * 0.5, (y0 + y1) * 0.5, width, height, g3);
          subR[si] = rSum * inv * g3[0];
          subG[si] = gSum * inv * g3[1];
          subB[si] = bSum * inv * g3[2];
        } else {
          subR[si] = rSum * inv;
          subG[si] = gSum * inv;
          subB[si] = bSum * inv;
        }
      }
    }
  }

  // Macro Guided Filter (global illumination compression)
  const rMacro = Math.max(4, Math.round((Math.min(width, height) * 0.045) / subFactor));
  const macro = computeSelfGuided(subI, sw, sh, rMacro, 0.015);

  // Mid-Scale Guided Filter (local Clarity / structure)
  const rMid = Math.max(2, Math.round((Math.min(width, height) * 0.009) / subFactor));
  const mid = computeSelfGuided(subI, sw, sh, rMid, 0.008);

  // 3. Robust 1%..99.5% black/white anchoring on macro base layer
  const baseSample = new Float32Array(sn);
  for (let i = 0; i < sn; i++) {
    baseSample[i] = macro.meanA[i] * subI[i] + macro.meanB[i];
  }
  const { low: bLow, high: bHigh } = computePercentiles(baseSample, 0.01, 0.995);
  const span = Math.max(0.45, bHigh - bLow);

  // AgX-calibrated log10 display range: -2.35 (rich black) to +0.62 (smooth bright highlights)
  const targetLow = -2.35 + blacksAmt * 0.55;
  const targetHigh = 0.62 + whitesAmt * 0.45;
  const targetSpan = Math.max(1.2, targetHigh - targetLow);
  const expShiftLog10 = expEv * 0.30103;
  const clarityMult = 1.0 + clarityAmt * 1.1;
  const fineGain = 1.12;

  // 4. Optional Guided Dark Channel Dehaze transmission map on subsampled grid (~3 MB)
  let tMap = null;
  const dehazeAirlight = 0.92;
  if (dehazeAmt > 0.005 && subR) {
    const rawTrans = new Float32Array(sn);
    const omega = dehazeAmt * 0.58;
    const tmpRgb = new Float32Array(3);

    for (let i = 0; i < sn; i++) {
      const L = subI[i];
      const baseMacro = baseSample[i];
      const baseMid = mid.meanA[i] * L + mid.meanB[i];
      const uRaw = (baseMacro - bLow) / span;
      const u = uRaw < 0 ? 0 : uRaw > 1 ? 1 : uRaw;
      const uShaped = uRaw <= 0 ? uRaw : uRaw >= 1 ? uRaw : Math.pow(u, 0.76);
      let baseOut = targetLow + uShaped * targetSpan;
      if (shAmt !== 0) baseOut += shAmt * 0.65 * (1 - u) * (1 - u);
      if (hiAmt !== 0) baseOut += hiAmt * 0.65 * u * u;

      const logOut = baseOut + (baseMid - baseMacro) * clarityMult + (L - baseMid) * fineGain + expShiftLog10;
      const lumOut = Math.pow(10, logOut);
      const sLum = Math.max(1e-5, 0.2126 * subR[i] + 0.7152 * subG[i] + 0.0722 * subB[i]);
      const gain = lumOut / sLum;

      agxLinearToDisplay(subR[i] * gain * wbR, subG[i] * gain, subB[i] * gain * wbB, tmpRgb);
      const dark = Math.min(tmpRgb[0], tmpRgb[1], tmpRgb[2]);
      rawTrans[i] = 1 - omega * Math.min(1, dark / dehazeAirlight);
    }

    // Refine transmission map with cross-guided filter using log-luminance guide so ridge stays halo-free
    const rDehaze = Math.max(4, Math.round(rMacro * 0.7));
    tMap = computeCrossGuided(subI, rawTrans, sw, sh, rDehaze, 0.01);
    for (let i = 0; i < sn; i++) {
      const t = tMap[i];
      tMap[i] = t < 0.42 ? 0.42 : t > 1.0 ? 1.0 : t;
    }
  }

  // 5. Single Full-Res Pixel Pass: Reconstruct + GainMap + AgX + Dehaze + Contrast/Vibrance
  const rgba = new Uint8ClampedArray(n * 4);
  const invScaleX = sw / width;
  const invScaleY = sh / height;
  const rgb3 = new Float32Array(3);

  const mA = macro.meanA;
  const mB = macro.meanB;
  const cA = mid.meanA;
  const cB = mid.meanB;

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
      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      const aMac = mA[i00] * w00 + mA[i10] * w10 + mA[i01] * w01 + mA[i11] * w11;
      const bMac = mB[i00] * w00 + mB[i10] * w10 + mB[i01] * w01 + mB[i11] * w11;
      const aMid = cA[i00] * w00 + cA[i10] * w10 + cA[i01] * w01 + cA[i11] * w11;
      const bMid = cB[i00] * w00 + cB[i10] * w10 + cB[i01] * w01 + cB[i11] * w11;

      const pIdx = row + x;
      const L = logLum[pIdx];
      const baseMacro = aMac * L + bMac;
      const baseMid = aMid * L + bMid;
      const midDetail = baseMid - baseMacro;
      const fineDetail = L - baseMid;

      const uRaw = (baseMacro - bLow) / span;
      const u = uRaw < 0 ? 0 : uRaw > 1 ? 1 : uRaw;
      const uShaped = uRaw <= 0 ? uRaw : uRaw >= 1 ? uRaw : Math.pow(u, 0.76);

      let baseOut = targetLow + uShaped * targetSpan;
      if (shAmt !== 0) {
        const shW = (1 - u) * (1 - u);
        baseOut += shAmt * 0.65 * shW;
      }
      if (hiAmt !== 0) {
        const hiW = u * u;
        baseOut += hiAmt * 0.65 * hiW;
      }

      const logOut = baseOut + midDetail * clarityMult + fineDetail * fineGain + expShiftLog10;
      const lumOut = Math.pow(10, logOut);

      const idx = pIdx * 3;
      let sr = hdrRgb[idx];
      let sg = hdrRgb[idx + 1];
      let sb = hdrRgb[idx + 2];
      if (hasGainMap) {
        sampleGainMapRgb(gainCtx, x, y, width, height, g3);
        sr *= g3[0];
        sg *= g3[1];
        sb *= g3[2];
      }

      const gain = lumOut / baseLum[pIdx];
      agxLinearToDisplay(sr * gain * wbR, sg * gain, sb * gain * wbB, rgb3);

      // Apply guided Dark Channel Dehaze in display space (preserves bright white fixed point)
      if (tMap) {
        const t = tMap[i00] * w00 + tMap[i10] * w10 + tMap[i01] * w01 + tMap[i11] * w11;
        const invT = 1 / t;
        const veil = dehazeAirlight * (1 - t);
        rgb3[0] = Math.max(0, Math.min(1, (rgb3[0] - veil) * invT));
        rgb3[1] = Math.max(0, Math.min(1, (rgb3[1] - veil) * invT));
        rgb3[2] = Math.max(0, Math.min(1, (rgb3[2] - veil) * invT));
      }

      finishColorInPlace(rgb3, contrast, vibrance);
      const o = pIdx * 4;
      rgba[o] = (rgb3[0] * 255 + 0.5) | 0;
      rgba[o + 1] = (rgb3[1] * 255 + 0.5) | 0;
      rgba[o + 2] = (rgb3[2] * 255 + 0.5) | 0;
      rgba[o + 3] = 255;
    }
  }

  // 6. Shadow Chrominance Denoise (removes deep shadow color noise while preserving 100% sharpness)
  denoiseShadowChroma(rgba, width, height);

  return rgba;
}

/* =========================================================================
 * Fast Guided Filter Core (Self-Guided & Cross-Guided O(N) Box Filters)
 * ========================================================================= */

function computeSelfGuided(I, w, h, radius, eps) {
  const n = w * h;
  const II = new Float32Array(n);
  for (let i = 0; i < n; i++) II[i] = I[i] * I[i];

  const tmp = new Float32Array(n);
  const meanI = new Float32Array(n);
  const meanII = new Float32Array(n);

  boxFilter2D(I, meanI, tmp, w, h, radius);
  boxFilter2D(II, meanII, tmp, w, h, radius);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, meanII[i] - meanI[i] * meanI[i]);
    const ai = varI / (varI + eps);
    a[i] = ai;
    b[i] = meanI[i] * (1 - ai);
  }

  const meanA = new Float32Array(n);
  const meanB = new Float32Array(n);
  boxFilter2D(a, meanA, tmp, w, h, radius);
  boxFilter2D(b, meanB, tmp, w, h, radius);

  return { meanA, meanB };
}

function computeCrossGuided(I, P, w, h, radius, eps) {
  const n = w * h;
  const II = new Float32Array(n);
  const IP = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    II[i] = I[i] * I[i];
    IP[i] = I[i] * P[i];
  }

  const tmp = new Float32Array(n);
  const meanI = new Float32Array(n);
  const meanP = new Float32Array(n);
  const meanII = new Float32Array(n);
  const meanIP = new Float32Array(n);

  boxFilter2D(I, meanI, tmp, w, h, radius);
  boxFilter2D(P, meanP, tmp, w, h, radius);
  boxFilter2D(II, meanII, tmp, w, h, radius);
  boxFilter2D(IP, meanIP, tmp, w, h, radius);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, meanII[i] - meanI[i] * meanI[i]);
    const covIP = meanIP[i] - meanI[i] * meanP[i];
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanI[i];
  }

  const meanA = new Float32Array(n);
  const meanB = new Float32Array(n);
  boxFilter2D(a, meanA, tmp, w, h, radius);
  boxFilter2D(b, meanB, tmp, w, h, radius);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = meanA[i] * I[i] + meanB[i];
  }
  return out;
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
 * Half-Res YCbCr Shadow Chrominance Denoise (~36 MB at 12MP)
 * ========================================================================= */

function denoiseShadowChroma(rgba, width, height) {
  const hw = Math.max(16, width >> 1);
  const hh = Math.max(16, height >> 1);
  const hn = hw * hh;

  const cbHalf = new Float32Array(hn);
  const crHalf = new Float32Array(hn);

  for (let y = 0; y < hh; y++) {
    const sy = Math.min(height - 1, y * 2);
    const sy1 = Math.min(height - 1, sy + 1);
    const r0 = sy * width;
    const r1 = sy1 * width;
    const hRow = y * hw;

    for (let x = 0; x < hw; x++) {
      const sx = Math.min(width - 1, x * 2);
      const sx1 = Math.min(width - 1, sx + 1);

      const i0 = (r0 + sx) * 4;
      const i1 = (r0 + sx1) * 4;
      const i2 = (r1 + sx) * 4;
      const i3 = (r1 + sx1) * 4;

      const R = (rgba[i0] + rgba[i1] + rgba[i2] + rgba[i3]) * 0.25;
      const G = (rgba[i0 + 1] + rgba[i1 + 1] + rgba[i2 + 1] + rgba[i3 + 1]) * 0.25;
      const B = (rgba[i0 + 2] + rgba[i1 + 2] + rgba[i2 + 2] + rgba[i3 + 2]) * 0.25;

      const idx = hRow + x;
      cbHalf[idx] = -0.168736 * R - 0.331264 * G + 0.5 * B;
      crHalf[idx] = 0.5 * R - 0.418688 * G - 0.081312 * B;
    }
  }

  const tmp = new Float32Array(hn);
  const cbBlur = new Float32Array(hn);
  const crBlur = new Float32Array(hn);
  boxFilter2D(cbHalf, cbBlur, tmp, hw, hh, 2);
  boxFilter2D(crHalf, crBlur, tmp, hw, hh, 2);

  for (let y = 0; y < height; y++) {
    const fy = Math.min(hh - 1, y * 0.5);
    const y0 = Math.floor(fy);
    const y1 = Math.min(hh - 1, y0 + 1);
    const wy = fy - y0;
    const hr0 = y0 * hw;
    const hr1 = y1 * hw;
    const row = y * width;

    for (let x = 0; x < width; x++) {
      const o = (row + x) * 4;
      const R = rgba[o];
      const G = rgba[o + 1];
      const B = rgba[o + 2];
      const Y = 0.299 * R + 0.587 * G + 0.114 * B;
      if (Y >= 95) continue;

      const m = Math.min(1, (95 - Y) / 70);
      const fx = Math.min(hw - 1, x * 0.5);
      const x0 = Math.floor(fx);
      const x1 = Math.min(hw - 1, x0 + 1);
      const wx = fx - x0;

      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      const cbS =
        cbBlur[hr0 + x0] * w00 +
        cbBlur[hr0 + x1] * w10 +
        cbBlur[hr1 + x0] * w01 +
        cbBlur[hr1 + x1] * w11;
      const crS =
        crBlur[hr0 + x0] * w00 +
        crBlur[hr0 + x1] * w10 +
        crBlur[hr1 + x0] * w01 +
        crBlur[hr1 + x1] * w11;

      const origCb = -0.168736 * R - 0.331264 * G + 0.5 * B;
      const origCr = 0.5 * R - 0.418688 * G - 0.081312 * B;
      const cb = origCb + (cbS - origCb) * m;
      const cr = origCr + (crS - origCr) * m;

      const nR = Y + 1.402 * cr;
      const nG = Y - 0.344136 * cb - 0.714136 * cr;
      const nB = Y + 1.772 * cb;

      rgba[o] = nR < 0 ? 0 : nR > 255 ? 255 : (nR + 0.5) | 0;
      rgba[o + 1] = nG < 0 ? 0 : nG > 255 ? 255 : (nG + 0.5) | 0;
      rgba[o + 2] = nB < 0 ? 0 : nB > 255 ? 255 : (nB + 0.5) | 0;
    }
  }
}

/* =========================================================================
 * Mode 2: Global ACES Filmic (Comparison Mode)
 * ========================================================================= */

function toneMapAcesFilmic(hdrRgb, width, height, params, gainCtx) {
  const n = width * height;
  const rgba = new Uint8ClampedArray(n * 4);

  const expMult = Math.pow(2, (params.exposure || 0) + 0.8);
  const shAmt = (params.shadows || 0) / 100;
  const hiAmt = (params.highlights || 0) / 100;
  const warmthAmt = (params.warmth || 0) / 100;
  const contrast = params.contrast || 0;
  const vibrance = params.vibrance || 0;

  const wbR = 1 + 0.22 * warmthAmt;
  const wbB = 1 - 0.22 * warmthAmt;
  const hasGainMap = Boolean(gainCtx && gainCtx.gainMaps && gainCtx.gainMaps.length > 0);
  const g3 = new Float32Array(3);
  const rgb3 = new Float32Array(3);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const pIdx = row + x;
      const idx = pIdx * 3;
      let r = Math.max(0, hdrRgb[idx] * expMult);
      let g = Math.max(0, hdrRgb[idx + 1] * expMult);
      let b = Math.max(0, hdrRgb[idx + 2] * expMult);

      if (hasGainMap) {
        sampleGainMapRgb(gainCtx, x, y, width, height, g3);
        r *= g3[0];
        g *= g3[1];
        b *= g3[2];
      }

      r *= wbR;
      b *= wbB;

      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (lum > 1e-6 && (shAmt !== 0 || hiAmt !== 0)) {
        const shMask = Math.exp(-lum * 3.0);
        const hiMask = lum / (lum + 0.5);
        const gain = Math.pow(2, shAmt * 2.0 * shMask + hiAmt * 1.4 * hiMask);
        r *= gain;
        g *= gain;
        b *= gain;
      }

      rgb3[0] = linearToSrgb(acesCurve(r));
      rgb3[1] = linearToSrgb(acesCurve(g));
      rgb3[2] = linearToSrgb(acesCurve(b));

      finishColorInPlace(rgb3, contrast, vibrance);
      const o = pIdx * 4;
      rgba[o] = (rgb3[0] * 255 + 0.5) | 0;
      rgba[o + 1] = (rgb3[1] * 255 + 0.5) | 0;
      rgba[o + 2] = (rgb3[2] * 255 + 0.5) | 0;
      rgba[o + 3] = 255;
    }
  }

  return rgba;
}
