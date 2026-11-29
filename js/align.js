/**
 * 2-Stage Coarse-to-Fine Euclidean Alignment for DJI AEB Brackets
 * Stage A: 4-level Pyramid Median Threshold Bitmap (MTB) for large X/Y wind drift
 * Stage B: Gain/bias-invariant Euclidean ECC (Gauss-Newton) for sub-pixel shift + rotation
 *
 * Warp convention:
 * Given a pixel (x, y) in the reference frame, the corresponding coordinate (x', y')
 * to sample in the moving bracket is:
 *   x' =  cos(theta)*(x - cx) - sin(theta)*(y - cy) + cx + tx
 *   y' =  sin(theta)*(x - cx) + cos(theta)*(y - cy) + cy + ty
 */

/**
 * Downscales an RGBA (Uint8ClampedArray) or RGB (Float32Array) image
 * into a compact normalized [0..1] grayscale Float32Array proxy.
 */
export function buildGrayProxy(pixels, srcWidth, srcHeight, channels = 4, targetMaxDim = 640) {
  const scale = Math.min(1, targetMaxDim / Math.max(srcWidth, srcHeight));
  const width = Math.max(64, Math.round(srcWidth * scale));
  const height = Math.max(64, Math.round(srcHeight * scale));
  const data = new Float32Array(width * height);

  const xRatio = srcWidth / width;
  const yRatio = srcHeight / height;
  const norm = pixels instanceof Float32Array ? 1 : 1 / 255;

  for (let y = 0; y < height; y++) {
    const sy0 = Math.floor(y * yRatio);
    const sy1 = Math.min(srcHeight - 1, Math.max(sy0 + 1, Math.floor((y + 1) * yRatio)));

    for (let x = 0; x < width; x++) {
      const sx0 = Math.floor(x * xRatio);
      const sx1 = Math.min(srcWidth - 1, Math.max(sx0 + 1, Math.floor((x + 1) * xRatio)));

      let sum = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOffset = sy * srcWidth * channels;
        for (let sx = sx0; sx < sx1; sx++) {
          const idx = rowOffset + sx * channels;
          const r = pixels[idx] * norm;
          const g = pixels[idx + 1] * norm;
          const b = pixels[idx + 2] * norm;
          sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
          count++;
        }
      }
      data[y * width + x] = count > 0 ? sum / count : 0;
    }
  }

  return { data, width, height };
}

/**
 * Aligns movProxy to refProxy and returns the rigid warp in FULL-RES pixel coordinates.
 */
export function alignToReference(refProxy, movProxy, fullWidth, fullHeight) {
  const { width, height } = refProxy;
  const scaleX = fullWidth / width;
  const scaleY = fullHeight / height;

  // Stage A: Coarse X/Y shift via 4-level Pyramid MTB
  const coarse = runPyramidMTB(refProxy, movProxy, 4);

  // Stage B: Sub-pixel X/Y + rotation via 2-level ECC refinement
  const refined = runPyramidECC(refProxy, movProxy, coarse.tx, coarse.ty);

  return {
    tx: refined.tx * scaleX,
    ty: refined.ty * scaleY,
    theta: refined.theta, // radians
    correlation: refined.correlation,
    coarseShiftProxy: coarse
  };
}

/**
 * Computes the largest axis-aligned inner rectangle [x, y, width, height]
 * that maps strictly inside every aligned bracket (eliminates black borders).
 */
export function computeOverlapCrop(width, height, transforms, pad = 2) {
  let left = pad;
  let right = width - 1 - pad;
  let top = pad;
  let bottom = height - 1 - pad;

  const cx = width * 0.5;
  const cy = height * 0.5;

  // Iteratively pull in any edge whose corners map outside a bracket
  for (let pass = 0; pass < 6; pass++) {
    for (const t of transforms) {
      const cos = Math.cos(t.theta);
      const sin = Math.sin(t.theta);

      const corners = [
        [left, top],
        [right, top],
        [left, bottom],
        [right, bottom]
      ];

      for (const [x, y] of corners) {
        const u = x - cx;
        const v = y - cy;
        const xp = cos * u - sin * v + cx + t.tx;
        const yp = sin * u + cos * v + cy + t.ty;

        if (xp < pad) left += pad - xp;
        if (xp > width - 1 - pad) right -= xp - (width - 1 - pad);
        if (yp < pad) top += pad - yp;
        if (yp > height - 1 - pad) bottom -= yp - (height - 1 - pad);
      }
    }
  }

  const x = Math.max(0, Math.ceil(left));
  const y = Math.max(0, Math.ceil(top));
  const maxX = Math.min(width, Math.floor(right));
  const maxY = Math.min(height, Math.floor(bottom));

  return {
    x,
    y,
    width: Math.max(1, maxX - x),
    height: Math.max(1, maxY - y)
  };
}

/* =========================================================================
 * Stage A: Pyramid Median Threshold Bitmap (MTB)
 * ========================================================================= */

function downsample2x(img) {
  const w = Math.floor(img.width / 2);
  const h = Math.floor(img.height / 2);
  const out = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const sy = y * 2;
    const row0 = sy * img.width;
    const row1 = (sy + 1) * img.width;
    for (let x = 0; x < w; x++) {
      const sx = x * 2;
      out[y * w + x] =
        0.25 *
        (img.data[row0 + sx] +
          img.data[row0 + sx + 1] +
          img.data[row1 + sx] +
          img.data[row1 + sx + 1]);
    }
  }
  return { data: out, width: w, height: h };
}

function buildPyramid(img, levels) {
  const pyr = [img];
  for (let i = 1; i < levels; i++) {
    const prev = pyr[i - 1];
    if (prev.width < 64 || prev.height < 64) break;
    pyr.push(downsample2x(prev));
  }
  return pyr;
}

function computeMedian(data) {
  // Fast 256-bin histogram median
  const hist = new Uint32Array(256);
  const n = data.length;
  for (let i = 0; i < n; i++) {
    const bin = Math.max(0, Math.min(255, (data[i] * 255) | 0));
    hist[bin]++;
  }
  const half = n >> 1;
  let acc = 0;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= half) return b / 255;
  }
  return 0.5;
}

function buildMTB(img, tol = 0.015) {
  const med = computeMedian(img.data);
  const n = img.data.length;
  const bits = new Uint8Array(n);
  const mask = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const v = img.data[i];
    bits[i] = v > med ? 1 : 0;
    mask[i] = Math.abs(v - med) > tol ? 1 : 0;
  }
  return { bits, mask, width: img.width, height: img.height };
}

function runPyramidMTB(refImg, movImg, levels = 4) {
  const refPyr = buildPyramid(refImg, levels);
  const movPyr = buildPyramid(movImg, levels);

  let tx = 0;
  let ty = 0;

  for (let lvl = refPyr.length - 1; lvl >= 0; lvl--) {
    tx *= 2;
    ty *= 2;

    const rMtb = buildMTB(refPyr[lvl]);
    const mMtb = buildMTB(movPyr[lvl]);
    const w = rMtb.width;
    const h = rMtb.height;

    // Wider search at coarsest level, +/-1 px refinement on finer levels
    const radius = lvl === refPyr.length - 1 ? 4 : 1;
    let bestErr = Infinity;
    let bestDx = tx;
    let bestDy = ty;

    const marginX = Math.max(4, Math.floor(w * 0.05));
    const marginY = Math.max(4, Math.floor(h * 0.05));

    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const curTx = tx + dx;
        const curTy = ty + dy;
        let err = 0;
        let valid = 0;

        for (let y = marginY; y < h - marginY; y++) {
          const my = y + curTy;
          if (my < 0 || my >= h) continue;
          const rRow = y * w;
          const mRow = my * w;

          for (let x = marginX; x < w - marginX; x++) {
            const mx = x + curTx;
            if (mx < 0 || mx >= w) continue;

            const rIdx = rRow + x;
            const mIdx = mRow + mx;
            if (rMtb.mask[rIdx] & mMtb.mask[mIdx]) {
              err += rMtb.bits[rIdx] ^ mMtb.bits[mIdx];
              valid++;
            }
          }
        }

        const normErr = valid > 50 ? err / valid : Infinity;
        if (normErr < bestErr) {
          bestErr = normErr;
          bestDx = curTx;
          bestDy = curTy;
        }
      }
    }

    tx = bestDx;
    ty = bestDy;
  }

  return { tx, ty };
}

/* =========================================================================
 * Stage B: Sub-Pixel Euclidean ECC (Shift + Rotation)
 * ========================================================================= */

function computeGradients(img) {
  const { data, width: w, height: h } = img;
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      gx[i] = 0.5 * (data[i + 1] - data[i - 1]);
      gy[i] = 0.5 * (data[i + w] - data[i - w]);
    }
  }
  return { gx, gy };
}

function sampleBilinear(arr, w, h, x, y) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return NaN;

  const fx = x - x0;
  const fy = y - y0;
  const i00 = y0 * w + x0;
  const i10 = i00 + 1;
  const i01 = i00 + w;
  const i11 = i01 + 1;

  const top = arr[i00] + fx * (arr[i10] - arr[i00]);
  const bot = arr[i01] + fx * (arr[i11] - arr[i01]);
  return top + fy * (bot - top);
}

function solve3x3(H, b) {
  // Gaussian elimination with partial pivoting for 3x3 system
  const A = [
    [H[0], H[1], H[2], b[0]],
    [H[3], H[4], H[5], b[1]],
    [H[6], H[7], H[8], b[2]]
  ];

  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let row = col + 1; row < 3; row++) {
      if (Math.abs(A[row][col]) > Math.abs(A[pivot][col])) pivot = row;
    }
    if (Math.abs(A[pivot][col]) < 1e-12) return null;
    if (pivot !== col) {
      const tmp = A[col];
      A[col] = A[pivot];
      A[pivot] = tmp;
    }

    const div = A[col][col];
    for (let j = col; j < 4; j++) A[col][j] /= div;

    for (let row = 0; row < 3; row++) {
      if (row === col) continue;
      const factor = A[row][col];
      for (let j = col; j < 4; j++) A[row][j] -= factor * A[col][j];
    }
  }

  return [A[0][3], A[1][3], A[2][3]];
}

function runPyramidECC(refImg, movImg, initTx, initTy) {
  // 2-level coarse-to-fine ECC: half-proxy first, then full-proxy
  const refHalf = downsample2x(refImg);
  const movHalf = downsample2x(movImg);

  const coarseRes = refineECCLevel(refHalf, movHalf, initTx * 0.5, initTy * 0.5, 0, 15, 1);
  const fineRes = refineECCLevel(
    refImg,
    movImg,
    coarseRes.tx * 2,
    coarseRes.ty * 2,
    coarseRes.theta,
    12,
    2 // stride 2 on 640px proxy = fast + accurate
  );

  // Safety guard: if ECC somehow degraded or diverged wildly, fall back to MTB shift
  if (!Number.isFinite(fineRes.correlation) || Math.abs(fineRes.theta) > 0.14) {
    return { tx: initTx, ty: initTy, theta: 0, correlation: 0 };
  }

  return fineRes;
}

function refineECCLevel(refImg, movImg, initTx, initTy, initTheta, maxIter = 12, stride = 1) {
  const w = refImg.width;
  const h = refImg.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const { gx, gy } = computeGradients(movImg);

  let tx = initTx;
  let ty = initTy;
  let theta = initTheta;
  let damping = 1e-3;
  let bestRho = -1;

  const marginX = Math.max(4, Math.floor(w * 0.05));
  const marginY = Math.max(4, Math.floor(h * 0.05));
  const maxSamples = Math.ceil((w - 2 * marginX) / stride) * Math.ceil((h - 2 * marginY) / stride);

  // Reusable scratch buffers (zero GC pressure inside loop)
  const bufT = new Float32Array(maxSamples);
  const bufW = new Float32Array(maxSamples);
  const bufG0 = new Float32Array(maxSamples);
  const bufG1 = new Float32Array(maxSamples);
  const bufG2 = new Float32Array(maxSamples);

  for (let iter = 0; iter < maxIter; iter++) {
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);

    let count = 0;
    let sumT = 0;
    let sumW = 0;
    let sumG0 = 0;
    let sumG1 = 0;
    let sumG2 = 0;

    for (let y = marginY; y < h - marginY; y += stride) {
      const v = y - cy;
      const rowOffset = y * w;

      for (let x = marginX; x < w - marginX; x += stride) {
        const tVal = refImg.data[rowOffset + x];
        // Ignore crushed shadows and blown highlights in reference
        if (tVal < 0.03 || tVal > 0.95) continue;

        const u = x - cx;
        const xp = cos * u - sin * v + cx + tx;
        const yp = sin * u + cos * v + cy + ty;

        const wVal = sampleBilinear(movImg.data, w, h, xp, yp);
        if (Number.isNaN(wVal) || wVal < 0.03 || wVal > 0.95) continue;

        const ix = sampleBilinear(gx, w, h, xp, yp);
        const iy = sampleBilinear(gy, w, h, xp, yp);
        if (Number.isNaN(ix) || Number.isNaN(iy)) continue;

        // Steepest descent Jacobian for rigid (tx, ty, theta)
        const g0 = ix;
        const g1 = iy;
        const g2 = ix * (-sin * u - cos * v) + iy * (cos * u - sin * v);

        bufT[count] = tVal;
        bufW[count] = wVal;
        bufG0[count] = g0;
        bufG1[count] = g1;
        bufG2[count] = g2;

        sumT += tVal;
        sumW += wVal;
        sumG0 += g0;
        sumG1 += g1;
        sumG2 += g2;
        count++;
      }
    }

    if (count < 200) break;

    const meanT = sumT / count;
    const meanW = sumW / count;
    const meanG0 = sumG0 / count;
    const meanG1 = sumG1 / count;
    const meanG2 = sumG2 / count;

    // Compute norms & zero-mean correlation
    let normT2 = 0;
    let normW2 = 0;
    let dotTW = 0;
    for (let i = 0; i < count; i++) {
      const tz = bufT[i] - meanT;
      const wz = bufW[i] - meanW;
      normT2 += tz * tz;
      normW2 += wz * wz;
      dotTW += tz * wz;
    }

    if (normT2 < 1e-8 || normW2 < 1e-8) break;
    const invNormT = 1 / Math.sqrt(normT2);
    const invNormW = 1 / Math.sqrt(normW2);
    const rho = dotTW * invNormT * invNormW;
    bestRho = Math.max(bestRho, rho);

    // Optimal linear gain between zero-mean reference and moving patch
    const alpha = dotTW / normT2;

    // Build 3x3 Hessian (H = G^T G) and RHS (b = G^T (alpha*T_zm - W_zm))
    let h00 = 0, h01 = 0, h02 = 0;
    let h11 = 0, h12 = 0, h22 = 0;
    let b0 = 0, b1 = 0, b2 = 0;

    for (let i = 0; i < count; i++) {
      const g0 = bufG0[i] - meanG0;
      const g1 = bufG1[i] - meanG1;
      const g2 = bufG2[i] - meanG2;
      const err = alpha * (bufT[i] - meanT) - (bufW[i] - meanW);

      h00 += g0 * g0;
      h01 += g0 * g1;
      h02 += g0 * g2;
      h11 += g1 * g1;
      h12 += g1 * g2;
      h22 += g2 * g2;

      b0 += g0 * err;
      b1 += g1 * err;
      b2 += g2 * err;
    }

    // Scale-invariant Levenberg-Marquardt damping
    const H = [
      h00 * (1 + damping) + 1e-9, h01, h02,
      h01, h11 * (1 + damping) + 1e-9, h12,
      h02, h12, h22 * (1 + damping) + 1e-9
    ];

    const dp = solve3x3(H, [b0, b1, b2]);
    if (!dp) break;

    // Clamp single-iteration step for stability
    const dtx = Math.max(-4, Math.min(4, dp[0]));
    const dty = Math.max(-4, Math.min(4, dp[1]));
    const dth = Math.max(-0.02, Math.min(0.02, dp[2]));

    tx += dtx;
    ty += dty;
    theta += dth;

    // Convergence check (< 0.02 px shift and < 0.003 deg rotation)
    if (Math.abs(dtx) < 0.02 && Math.abs(dty) < 0.02 && Math.abs(dth) < 5e-5) {
      break;
    }
  }

  return { tx, ty, theta, correlation: bestRho };
}
