// 2-Stage Coarse-to-Fine Euclidean Alignment (MTB + Gauss-Newton ECC)

export function rgb16PpmToGrayProxy(ppmData, srcW, srcH, dataOffset, targetW = 768) {
  const scale = Math.min(1, targetW / srcW);
  const w = Math.max(64, Math.round(srcW * scale));
  const h = Math.max(64, Math.round(srcH * scale));
  const gray = new Float32Array(w * h);

  const stepX = srcW / w;
  const stepY = srcH / h;
  const inv65535 = 1 / 65535;

  for (let y = 0; y < h; y++) {
    const sy = Math.min(srcH - 1, Math.floor(y * stepY));
    const rowOff = dataOffset + sy * srcW * 6;
    const dstRow = y * w;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(srcW - 1, Math.floor(x * stepX));
      const p = rowOff + sx * 6;
      const r = ((ppmData[p] << 8) | ppmData[p + 1]) * inv65535;
      const g = ((ppmData[p + 2] << 8) | ppmData[p + 3]) * inv65535;
      const b = ((ppmData[p + 4] << 8) | ppmData[p + 5]) * inv65535;
      // Gamma-compressed luminance helps MTB & ECC in dark shadows
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      gray[dstRow + x] = Math.sqrt(Math.max(0, lum));
    }
  }
  return { data: gray, width: w, height: h };
}

function downsample2x(src, w, h) {
  const nw = Math.floor(w / 2);
  const nh = Math.floor(h / 2);
  const dst = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = y * 2;
    for (let x = 0; x < nw; x++) {
      const sx = x * 2;
      const i = sy * w + sx;
      dst[y * nw + x] = 0.25 * (src[i] + src[i + 1] + src[i + w] + src[i + w + 1]);
    }
  }
  return { data: dst, width: nw, height: nh };
}

function buildMTB(gray, w, h) {
  // Fast histogram-based median (256 bins)
  const hist = new Uint32Array(256);
  const n = w * h;
  for (let i = 0; i < n; i++) {
    const bin = Math.min(255, Math.max(0, (gray[i] * 255) | 0));
    hist[bin]++;
  }
  let acc = 0;
  let medBin = 128;
  const half = n >> 1;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= half) {
      medBin = b;
      break;
    }
  }
  const med = medBin / 255;
  const tol = 0.02;
  const bits = new Uint8Array(n);
  const mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const v = gray[i];
    bits[i] = v > med ? 1 : 0;
    mask[i] = Math.abs(v - med) > tol ? 1 : 0;
  }
  return { bits, mask };
}

function alignCoarseMTB(refImg, srcImg, levels = 4) {
  const refPyr = [refImg];
  const srcPyr = [srcImg];
  for (let l = 1; l < levels; l++) {
    refPyr.push(downsample2x(refPyr[l - 1].data, refPyr[l - 1].width, refPyr[l - 1].height));
    srcPyr.push(downsample2x(srcPyr[l - 1].data, srcPyr[l - 1].width, srcPyr[l - 1].height));
  }

  let tx = 0;
  let ty = 0;

  for (let l = levels - 1; l >= 0; l--) {
    tx *= 2;
    ty *= 2;
    const rL = refPyr[l];
    const sL = srcPyr[l];
    const rMTB = buildMTB(rL.data, rL.width, rL.height);
    const sMTB = buildMTB(sL.data, sL.width, sL.height);
    const w = rL.width;
    const h = rL.height;
    const pad = Math.max(4, Math.floor(Math.min(w, h) * 0.05));

    let bestErr = Infinity;
    let bestDx = 0;
    let bestDy = 0;

    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const ox = tx + dx;
        const oy = ty + dy;
        let err = 0;
        let count = 0;

        for (let y = pad; y < h - pad; y += 2) {
          const sy = y + oy;
          if (sy < 0 || sy >= h) continue;
          const rRow = y * w;
          const sRow = sy * w;
          for (let x = pad; x < w - pad; x += 2) {
            const sx = x + ox;
            if (sx < 0 || sx >= w) continue;
            const ri = rRow + x;
            const si = sRow + sx;
            if (rMTB.mask[ri] && sMTB.mask[si]) {
              if (rMTB.bits[ri] !== sMTB.bits[si]) err++;
              count++;
            }
          }
        }
        const score = count > 50 ? err / count : Infinity;
        if (score < bestErr) {
          bestErr = score;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
    tx += bestDx;
    ty += bestDy;
  }

  return { tx, ty };
}

function solve3x3(A, b) {
  // Gaussian elimination with partial pivoting for 3x3 system
  const M = [
    [A[0], A[1], A[2], b[0]],
    [A[3], A[4], A[5], b[1]],
    [A[6], A[7], A[8], b[2]]
  ];
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    if (pivot !== col) [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    for (let c = col; c < 4; c++) M[col][c] /= diag;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

function refineECC(refImg, srcImg, initTx, initTy, maxIters = 15) {
  const w = refImg.width;
  const h = refImg.height;
  const ref = refImg.data;
  const src = srcImg.data;
  const cx = w * 0.5;
  const cy = h * 0.5;

  // Precompute source spatial gradients
  const gxArr = new Float32Array(w * h);
  const gyArr = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      gxArr[row + x] = 0.5 * (src[row + x + 1] - src[row + x - 1]);
      gyArr[row + x] = 0.5 * (src[row + w + x] - src[row - w + x]);
    }
  }

  let tx = initTx;
  let ty = initTy;
  let theta = 0;
  const margin = Math.max(12, Math.floor(Math.min(w, h) * 0.06));
  const step = 2; // Sample every 2nd pixel on proxy for speed

  for (let iter = 0; iter < maxIters; iter++) {
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    // Pass 1: compute means over valid (non-clipped) overlap
    let sumR = 0, sumS = 0, count = 0;
    for (let y = margin; y < h - margin; y += step) {
      const dy = y - cy;
      for (let x = margin; x < w - margin; x += step) {
        const rv = ref[y * w + x];
        if (rv < 0.08 || rv > 0.96) continue;
        const dx = x - cx;
        const sx = cosT * dx - sinT * dy + cx + tx;
        const sy = sinT * dx + cosT * dy + cy + ty;
        if (sx < 1 || sx >= w - 2 || sy < 1 || sy >= h - 2) continue;

        const ix = sx | 0;
        const iy = sy | 0;
        const fx = sx - ix;
        const fy = sy - iy;
        const i00 = iy * w + ix;
        const sv =
          (1 - fx) * (1 - fy) * src[i00] +
          fx * (1 - fy) * src[i00 + 1] +
          (1 - fx) * fy * src[i00 + w] +
          fx * fy * src[i00 + w + 1];

        if (sv < 0.08 || sv > 0.96) continue;
        sumR += rv;
        sumS += sv;
        count++;
      }
    }
    if (count < 200) break;

    const meanR = sumR / count;
    const meanS = sumS / count;

    // Pass 2: compute std deviations
    let varR = 0, varS = 0;
    for (let y = margin; y < h - margin; y += step) {
      const dy = y - cy;
      for (let x = margin; x < w - margin; x += step) {
        const rv = ref[y * w + x];
        if (rv < 0.08 || rv > 0.96) continue;
        const dx = x - cx;
        const sx = cosT * dx - sinT * dy + cx + tx;
        const sy = sinT * dx + cosT * dy + cy + ty;
        if (sx < 1 || sx >= w - 2 || sy < 1 || sy >= h - 2) continue;

        const ix = sx | 0;
        const iy = sy | 0;
        const fx = sx - ix;
        const fy = sy - iy;
        const i00 = iy * w + ix;
        const sv =
          (1 - fx) * (1 - fy) * src[i00] +
          fx * (1 - fy) * src[i00 + 1] +
          (1 - fx) * fy * src[i00 + w] +
          fx * fy * src[i00 + w + 1];

        if (sv < 0.08 || sv > 0.96) continue;
        const dr = rv - meanR;
        const ds = sv - meanS;
        varR += dr * dr;
        varS += ds * ds;
      }
    }
    const invStdR = 1 / Math.sqrt(varR + 1e-8);
    const invStdS = 
