/**
 * 16-bit Uncompressed Linear DNG (v1.4) Binary Encoder + Reference Lens-Tag & GainMap Parser
 * - Extracts DJI OpcodeList3 (Tag 51022) & camera metadata from IFD0 / SubIFDs
 * - Parses DNG Opcode ID 9 (GainMap) grids so in-app JPGs match Lightroom's vignette fix
 * - Packs a Linear sRGB (D65) Float32 HDR buffer into a standards-compliant Linear DNG
 */

const TYPE_BYTE = 1;
const TYPE_ASCII = 2;
const TYPE_SHORT = 3;
const TYPE_LONG = 4;
const TYPE_RATIONAL = 5;
const TYPE_UNDEFINED = 7;
const TYPE_SRATIONAL = 10;

// Standard CIE XYZ (D65) -> Linear sRGB (D65) 3x3 matrix
const XYZ_D65_TO_SRGB = [
   3.2404542, -1.5371385, -0.4985314,
  -0.9692660,  1.8760108,  0.0415560,
   0.0556434, -0.2040259,  1.0572252
];

/**
 * Scans IFD0 and all SubIFDs of a reference DJI DNG ArrayBuffer to extract
 * OpcodeList3 (Tag 51022) and camera identity strings.
 */
export function extractDngLensTags(arrayBuffer) {
  const result = {
    opcodeList3: null,
    opcodeList2Bytes: 0,
    make: null,
    model: null,
    uniqueCameraModel: null
  };

  if (!arrayBuffer || arrayBuffer.byteLength < 16) return result;

  const view = new DataView(arrayBuffer);
  const u8 = new Uint8Array(arrayBuffer);

  const b0 = u8[0];
  const b1 = u8[1];
  let le;
  if (b0 === 0x49 && b1 === 0x49) le = true;
  else if (b0 === 0x4d && b1 === 0x4d) le = false;
  else return result;

  if (view.getUint16(2, le) !== 42) return result;

  const firstIfd = view.getUint32(4, le);
  const queue = [firstIfd];
  const visited = new Set();

  while (queue.length > 0) {
    const ifdOff = queue.shift();
    if (!ifdOff || visited.has(ifdOff) || ifdOff + 2 > arrayBuffer.byteLength) continue;
    visited.add(ifdOff);

    const numEntries = view.getUint16(ifdOff, le);
    const endOfEntries = ifdOff + 2 + numEntries * 12;
    if (endOfEntries > arrayBuffer.byteLength) continue;

    for (let i = 0; i < numEntries; i++) {
      const entryOff = ifdOff + 2 + i * 12;
      const tagId = view.getUint16(entryOff, le);
      const type = view.getUint16(entryOff + 2, le);
      const count = view.getUint32(entryOff + 4, le);
      const byteSize = getTagByteSize(type, count);
      const valOff = byteSize <= 4 ? entryOff + 8 : view.getUint32(entryOff + 8, le);

      if (valOff + byteSize > arrayBuffer.byteLength) continue;

      if (tagId === 330 && (type === TYPE_LONG || type === 13)) {
        for (let k = 0; k < count; k++) {
          const subOff = view.getUint32(valOff + k * 4, le);
          if (subOff && !visited.has(subOff)) queue.push(subOff);
        }
      } else if (tagId === 51022 && byteSize > 0) {
        result.opcodeList3 = new Uint8Array(arrayBuffer.slice(valOff, valOff + byteSize));
      } else if (tagId === 51009 && byteSize > 0) {
        result.opcodeList2Bytes = byteSize;
      } else if (tagId === 271 && type === TYPE_ASCII && !result.make) {
        result.make = readAscii(u8, valOff, count);
      } else if (tagId === 272 && type === TYPE_ASCII && !result.model) {
        result.model = readAscii(u8, valOff, count);
      } else if (tagId === 50708 && type === TYPE_ASCII && !result.uniqueCameraModel) {
        result.uniqueCameraModel = readAscii(u8, valOff, count);
      }
    }

    if (endOfEntries + 4 <= arrayBuffer.byteLength) {
      const nextIfd = view.getUint32(endOfEntries, le);
      if (nextIfd && !visited.has(nextIfd)) queue.push(nextIfd);
    }
  }

  return result;
}

/**
 * Parses DNG Opcode ID 9 (GainMap) grids out of a big-endian OpcodeList3 payload.
 * Used to apply factory vignette correction to in-app previews and JPG exports.
 */
export function parseOpcodeList3GainMaps(opcodeBytes) {
  const maps = [];
  if (!opcodeBytes || opcodeBytes.byteLength < 20) return maps;

  const view = new DataView(
    opcodeBytes.buffer,
    opcodeBytes.byteOffset,
    opcodeBytes.byteLength
  );
  const totalLen = opcodeBytes.byteLength;
  const numOpcodes = view.getUint32(0, false); // Opcode lists are always big-endian
  let pos = 4;

  for (let k = 0; k < numOpcodes && pos + 16 <= totalLen; k++) {
    const opcodeId = view.getUint32(pos, false);
    const paramBytes = view.getUint32(pos + 12, false);
    const paramStart = pos + 16;
    const nextPos = paramStart + paramBytes;
    if (nextPos > totalLen) break;

    if (opcodeId === 9 && paramBytes >= 76) {
      const top = view.getUint32(paramStart + 0, false);
      const left = view.getUint32(paramStart + 4, false);
      const bottom = view.getUint32(paramStart + 8, false);
      const right = view.getUint32(paramStart + 12, false);
      const plane = view.getUint32(paramStart + 16, false);
      const planes = view.getUint32(paramStart + 20, false);
      const mapPointsV = view.getUint32(paramStart + 32, false);
      const mapPointsH = view.getUint32(paramStart + 36, false);
      const mapSpacingV = view.getFloat64(paramStart + 40, false);
      const mapSpacingH = view.getFloat64(paramStart + 48, false);
      const mapOriginV = view.getFloat64(paramStart + 56, false);
      const mapOriginH = view.getFloat64(paramStart + 64, false);
      const mapPlanes = view.getUint32(paramStart + 72, false);

      const floatCount = mapPointsV * mapPointsH * mapPlanes;
      if (
        mapPointsV >= 2 &&
        mapPointsH >= 2 &&
        mapPlanes >= 1 &&
        mapPlanes <= 4 &&
        mapSpacingV > 0 &&
        mapSpacingH > 0 &&
        76 + floatCount * 4 <= paramBytes
      ) {
        const gains = new Float32Array(floatCount);
        let fOff = paramStart + 76;
        for (let i = 0; i < floatCount; i++) {
          const g = view.getFloat32(fOff, false);
          gains[i] = Number.isFinite(g) && g > 0.25 && g < 6.0 ? g : 1.0;
          fOff += 4;
        }
        maps.push({
          top,
          left,
          bottom,
          right,
          plane,
          planes: Math.max(1, planes),
          mapPointsV,
          mapPointsH,
          mapSpacingV,
          mapSpacingH,
          mapOriginV,
          mapOriginH,
          mapPlanes,
          gains
        });
      }
    }

    pos = nextPos;
  }

  return maps;
}

function readAscii(u8, offset, count) {
  let str = '';
  for (let i = 0; i < count; i++) {
    const ch = u8[offset + i];
    if (ch === 0) break;
    str += String.fromCharCode(ch);
  }
  return str.trim();
}

/**
 * Encodes hdrRgb (Float32Array, length = width * height * 3) into a 16-bit Linear DNG ArrayBuffer.
 */
export function encodeLinearDng(hdrRgb, width, height, meta = {}, lensTags = null) {
  const numSamples = width * height * 3;

  // 1. Find peak value so highlights > 1.0 are preserved via BaselineExposure
  let peak = 1.0;
  for (let i = 0; i < numSamples; i++) {
    const v = hdrRgb[i];
    if (v > peak && Number.isFinite(v)) peak = v;
  }
  const scale = Math.min(16.0, Math.max(1.0, peak));
  const baselineEv = Math.log2(scale);

  const rawMake = (lensTags?.make || meta.make || 'DJI').trim();
  const rawModel = (lensTags?.model || meta.model || 'Mini 3 Pro').trim();
  // Append "Linear HDR" so Lightroom uses our Linear sRGB ColorMatrix1 instead of a raw Bayer profile
  const rawUnique = `${(lensTags?.uniqueCameraModel || `${rawMake} ${rawModel}`).trim()} Linear HDR`;

  const makeStr = `${rawMake}\0`;
  const modelStr = `${rawModel}\0`;
  const uniqueModelStr = `${rawUnique}\0`;
  const softwareStr = 'Drone HDR Merge\0';

  const pixelByteCount = numSamples * 2;

  // 2. Build IFD entries (MUST stay in strictly ascending tag ID order)
  const tags = [
    { id: 254, type: TYPE_LONG, count: 1, val: [0] },                                   // NewSubfileType
    { id: 256, type: TYPE_LONG, count: 1, val: [width] },                               // ImageWidth
    { id: 257, type: TYPE_LONG, count: 1, val: [height] },                              // ImageLength
    { id: 258, type: TYPE_SHORT, count: 3, val: [16, 16, 16] },                         // BitsPerSample
    { id: 259, type: TYPE_SHORT, count: 1, val: [1] },                                  // Compression (None)
    { id: 262, type: TYPE_SHORT, count: 1, val: [34892] },                              // Photometric (LinearRaw)
    { id: 271, type: TYPE_ASCII, count: makeStr.length, val: makeStr },                 // Make
    { id: 272, type: TYPE_ASCII, count: modelStr.length, val: modelStr },               // Model
    { id: 273, type: TYPE_LONG, count: 1, val: [0], isStripOffset: true },              // StripOffsets
    { id: 274, type: TYPE_SHORT, count: 1, val: [1] },                                  // Orientation (TopLeft)
    { id: 277, type: TYPE_SHORT, count: 1, val: [3] },                                  // SamplesPerPixel
    { id: 278, type: TYPE_LONG, count: 1, val: [height] },                              // RowsPerStrip
    { id: 279, type: TYPE_LONG, count: 1, val: [pixelByteCount] },                      // StripByteCounts
    { id: 284, type: TYPE_SHORT, count: 1, val: [1] },                                  // PlanarConfiguration
    { id: 305, type: TYPE_ASCII, count: softwareStr.length, val: softwareStr },         // Software
    { id: 339, type: TYPE_SHORT, count: 3, val: [1, 1, 1] },                            // SampleFormat (Uint)
    { id: 50706, type: TYPE_BYTE, count: 4, val: [1, 4, 0, 0] },                        // DNGVersion (1.4.0.0)
    { id: 50707, type: TYPE_BYTE, count: 4, val: [1, 4, 0, 0] },                        // DNGBackwardVersion
    { id: 50708, type: TYPE_ASCII, count: uniqueModelStr.length, val: uniqueModelStr }, // UniqueCameraModel
    { id: 50714, type: TYPE_SHORT, count: 3, val: [0, 0, 0] },                          // BlackLevel
    { id: 50717, type: TYPE_LONG, count: 3, val: [65535, 65535, 65535] },               // WhiteLevel
    { id: 50720, type: TYPE_LONG, count: 2, val: [width, height] },                     // DefaultCropSize
    { id: 50721, type: TYPE_SRATIONAL, count: 9, val: XYZ_D65_TO_SRGB },                // ColorMatrix1
    { id: 50728, type: TYPE_RATIONAL, count: 3, val: [1, 1, 1] },                       // AsShotNeutral
    { id: 50730, type: TYPE_SRATIONAL, count: 1, val: [baselineEv] },                   // BaselineExposure
    { id: 50778, type: TYPE_SHORT, count: 1, val: [21] }                                // CalibrationIlluminant1 (D65)
  ];

  const hasOpcode3 = Boolean(lensTags?.opcodeList3 && lensTags.opcodeList3.byteLength > 0);
  if (hasOpcode3) {
    tags.push({
      id: 51022,
      type: TYPE_UNDEFINED,
      count: lensTags.opcodeList3.byteLength,
      val: lensTags.opcodeList3
    });
  }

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

  for (const tag of tags) {
    if (tag.isStripOffset) {
      tag.val = [pixelDataOffset];
      break;
    }
  }

  // 4. Write TIFF/DNG header + IFD
  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  u8[0] = 0x49;
  u8[1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, ifdOffset, true);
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

  view.setUint32(entryPos, 0, true);

  for (const tag of extraBlocks) {
    writeTagValues(view, u8, tag.offset, tag.type, tag.val);
  }

  // 5. Pack 16-bit linear RGB pixels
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

  return { buffer, scale, baselineEv, hasOpcode3 };
}

function align4(n) {
  return (n + 3) & ~3;
}

function getTagByteSize(type, count) {
  switch (type) {
    case TYPE_BYTE:
    case TYPE_ASCII:
    case TYPE_UNDEFINED:
      return count;
    case TYPE_SHORT:
      return count * 2;
    case TYPE_LONG:
    case 13:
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

  if (type === TYPE_UNDEFINED) {
    u8.set(val, offset);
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
