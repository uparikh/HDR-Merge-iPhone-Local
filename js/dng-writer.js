/**
 * 16-bit Uncompressed Linear DNG (v1.4) Binary Encoder
 * Packs a Linear sRGB (D65) Float32 HDR buffer into a standards-compliant
 * Linear DNG with BaselineExposure highlight preservation for Lightroom & Apple Photos.
 */

const TYPE_BYTE = 1;
const TYPE_ASCII = 2;
const TYPE_SHORT = 3;
const TYPE_LONG = 4;
const TYPE_RATIONAL = 5;
const TYPE_SRATIONAL = 10;

// Standard CIE XYZ (D65) -> Linear sRGB (D65) 3x3 matrix
const XYZ_D65_TO_SRGB = [
   3.2404542, -1.5371385, -0.4985314,
  -0.9692660,  1.8760108,  0.0415560,
   0.0556434, -0.2040259,  1.0572252
];

/**
 * Encodes hdrRgb (Float32Array, length = width * height * 3) into a 16-bit Linear DNG ArrayBuffer.
 */
export function encodeLinearDng(hdrRgb, width, height, meta = {}) {
  const numSamples = width * height * 3;

  // 1. Find peak value so highlights > 1.0 are preserved via BaselineExposure
  let peak = 1.0;
  for (let i = 0; i < numSamples; i++) {
    const v = hdrRgb[i];
    if (v > peak && Number.isFinite(v)) peak = v;
  }
  // Cap extreme hot-pixel outliers at 16.0 (+4 EV above ref white)
  const scale = Math.min(16.0, Math.max(1.0, peak));
  const baselineEv = Math.log2(scale);

  const makeStr = `${(meta.make || 'DJI').trim()}\0`;
  const modelStr = `${(meta.model || 'Mini 3 Pro').trim()}\0`;
  const uniqueModelStr = `${(meta.make || 'DJI').trim()} ${(meta.model || 'Mini 3 Pro').trim()} HDR\0`;
  const softwareStr = 'Drone HDR Merge\0';

  const pixelByteCount = numSamples * 2;

  // 2. Build IFD entries (MUST stay in strictly ascending tag ID order)
  const tags = [
    { id: 254, type: TYPE_LONG, count: 1, val: [0] },                             // NewSubfileType (Full-res)
    { id: 256, type: TYPE_LONG, count: 1, val: [width] },                         // ImageWidth
    { id: 257, type: TYPE_LONG, count: 1, val: [height] },                        // ImageLength
    { id: 258, type: TYPE_SHORT, count: 3, val: [16, 16, 16] },                   // BitsPerSample
    { id: 259, type: TYPE_SHORT, count: 1, val: [1] },                            // Compression (None)
    { id: 262, type: TYPE_SHORT, count: 1, val: [34892] },                        // Photometric (LinearRaw)
    { id: 271, type: TYPE_ASCII, count: makeStr.length, val: makeStr },           // Make
    { id: 272, type: TYPE_ASCII, count: modelStr.length, val: modelStr },         // Model
    { id: 273, type: TYPE_LONG, count: 1, val: [0], isStripOffset: true },        // StripOffsets (patched below)
    { id: 274, type: TYPE_SHORT, count: 1, val: [1] },                            // Orientation (TopLeft)
    { id: 277, type: TYPE_SHORT, count: 1, val: [3] },                            // SamplesPerPixel
    { id: 278, type: TYPE_LONG, count: 1, val: [height] },                        // RowsPerStrip
    { id: 279, type: TYPE_LONG, count: 1, val: [pixelByteCount] },                // StripByteCounts
    { id: 284, type: TYPE_SHORT, count: 1, val: [1] },                            // PlanarConfiguration (Chunky)
    { id: 305, type: TYPE_ASCII, count: softwareStr.length, val: softwareStr },   // Software
    { id: 339, type: TYPE_SHORT, count: 3, val: [1, 1, 1] },                      // SampleFormat (Unsigned Int)
    { id: 50706, type: TYPE_BYTE, count: 4, val: [1, 4, 0, 0] },                  // DNGVersion (1.4.0.0)
    { id: 50707, type: TYPE_BYTE, count: 4, val: [1, 4, 0, 0] },                  // DNGBackwardVersion
    { id: 50708, type: TYPE_ASCII, count: uniqueModelStr.length, val: uniqueModelStr }, // UniqueCameraModel
    { id: 50714, type: TYPE_SHORT, count: 3, val: [0, 0, 0] },                    // BlackLevel
    { id: 50717, type: TYPE_LONG, count: 3, val: [65535, 65535, 65535] },         // WhiteLevel
    { id: 50720, type: TYPE_LONG, count: 2, val: [width, height] },               // DefaultCropSize
    { id: 50721, type: TYPE_SRATIONAL, count: 9, val: XYZ_D65_TO_SRGB },          // ColorMatrix1 (XYZ D65 -> sRGB)
    { id: 50728, type: TYPE_RATIONAL, count: 3, val: [1, 1, 1] },                 // AsShotNeutral
    { id: 50730, type: TYPE_SRATIONAL, count: 1, val: [baselineEv] },             // BaselineExposure
    { id: 50778, type: TYPE_SHORT, count: 1, val: [21] }                          // CalibrationIlluminant1 (D65)
  ];

  // 3. Calculate layout offsets
  const ifdOffset = 8;
  const ifdSize = 2 + tags.length * 12 + 4;
  let dataCursor = align4(ifdOffset + ifdSize);

  const extraBlocks = [];
  for (const tag of tags) {
    const byteLen = getTagByteSize(tag.type, tag.count);
    if (byteLen > 4) {
      tag.offset = dataCursor;
      extraBlocks.push(tag);
      dataCursor = align4(dataCursor + byteLen);
    }
  }

  const pixelDataOffset = align4(dataCursor);
  const totalBytes = pixelDataOffset + pixelByteCount;

  // Patch StripOffsets tag with final pixelDataOffset
  for (const tag of tags) {
    if (tag.isStripOffset) {
      tag.val = [pixelDataOffset];
      break;
    }
  }

  // 4. Allocate output ArrayBuffer & write TIFF/DNG header + IFD
  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  // Little-endian TIFF header ("II", 42, IFD0 offset)
  u8[0] = 0x49;
  u8[1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, ifdOffset, true);

  // Write IFD0 entry count
  view.setUint16(ifdOffset, tags.length, true);

  let entryPos = ifdOffset + 2;
  for (const tag of tags) {
    view.setUint16(entryPos, tag.id, true);
    view.setUint16(entryPos + 2, tag.type, true);
    view.setUint32(entryPos + 4, tag.count, true);

    const byteLen = getTagByteSize(tag.type, tag.count);
    if (byteLen <= 4) {
      writeTagValues(view, u8, entryPos + 8, tag.type, tag.val);
    } else {
      view.setUint32(entryPos + 8, tag.offset, true);
    }
    entryPos += 12;
  }

  // Next IFD offset = 0 (single IFD)
  view.setUint32(entryPos, 0, true);

  // Write out-of-line tag data blocks
  for (const tag of extraBlocks) {
    writeTagValues(view, u8, tag.offset, tag.type, tag.val);
  }

  // 5. Pack 16-bit linear RGB pixels (fast path on little-endian CPUs like iPhone ARM64)
  const invScale = 65535 / scale;
  const isLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

  if (isLE) {
    const out16 = new Uint16Array(buffer, pixelDataOffset, numSamples);
    for (let i = 0; i < numSamples; i++) {
      const v = hdrRgb[i] * invScale;
      out16[i] = v <= 0 ? 0 : v >= 65535 ? 65535 : (v + 0.5) | 0;
    }
  } else {
    let p = pixelDataOffset;
    for (let i = 0; i < numSamples; i++) {
      const v = hdrRgb[i] * invScale;
      const q = v <= 0 ? 0 : v >= 65535 ? 65535 : (v + 0.5) | 0;
      view.setUint16(p, q, true);
      p += 2;
    }
  }

  return { buffer, scale, baselineEv };
}

function align4(n) {
  return (n + 3) & ~3;
}

function getTagByteSize(type, count) {
  switch (type) {
    case TYPE_BYTE:
    case TYPE_ASCII:
      return count;
    case TYPE_SHORT:
      return count * 2;
    case TYPE_LONG:
      return count * 4;
    case TYPE_RATIONAL:
    case TYPE_SRATIONAL:
      return count * 8;
    default:
      return count;
  }
}

function writeTagValues(view, u8, offset, type, val) {
  if (type === TYPE_ASCII) {
    for (let i = 0; i < val.length; i++) {
      u8[offset + i] = val.charCodeAt(i) & 0x7f;
    }
    return;
  }

  let p = offset;
  for (let i = 0; i < val.length; i++) {
    const v = val[i];
    if (type === TYPE_BYTE) {
      u8[p] = v & 0xff;
      p += 1;
    } else if (type === TYPE_SHORT) {
      view.setUint16(p, v, true);
      p += 2;
    } else if (type === TYPE_LONG) {
      view.setUint32(p, v >>> 0, true);
      p += 4;
    } else if (type === TYPE_RATIONAL) {
      const den = 10000;
      view.setUint32(p, Math.max(0, Math.round(v * den)) >>> 0, true);
      view.setUint32(p + 4, den, true);
      p += 8;
    } else if (type === TYPE_SRATIONAL) {
      const den = 10000;
      view.setInt32(p, Math.round(v * den) | 0, true);
      view.setInt32(p + 4, den, true);
      p += 8;
    }
  }
}
