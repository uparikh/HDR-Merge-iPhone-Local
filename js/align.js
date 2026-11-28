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
          bestDy
