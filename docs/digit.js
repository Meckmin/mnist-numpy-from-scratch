// digit.js
// Preprocessing + forward pass for the MNIST demo, in plain JavaScript.
// This is a line-by-line port of preprocessing.py and the nn/ forward pass,
// so the browser sees exactly what the Python model saw.
//
// Works in the browser (window.Digit) and in Node (module.exports) for testing.

(function (root) {
  "use strict";

  const SIZE = 28; // MNIST canvas
  const BOX = 20;  // MNIST digits are scaled to fit a 20x20 box

  // Python's round() rounds halves to even (banker's rounding); Math.round does not.
  function roundHalfEven(x) {
    const r = Math.round(x);
    return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }

  function toUint8(x) {
    const r = roundHalfEven(x);
    return r < 0 ? 0 : r > 255 ? 255 : r;
  }

  // Steps 1-2: RGBA (black ink on white) -> inverted gray. 0 = background, 255 = ink.
  // Mirrors convert_grayscale (channel 0) + invert_colors (255 - img).
  function rgbaToInk(rgba, h, w) {
    const ink = new Uint8Array(h * w);
    for (let i = 0; i < h * w; i++) ink[i] = 255 - rgba[4 * i];
    return ink;
  }

  // Step 3: is_nonempty
  function isNonEmpty(ink) {
    for (let i = 0; i < ink.length; i++) if (ink[i] > 0) return true;
    return false;
  }

  // Step 4: crop to the bounding box of non-zero pixels.
  function crop(ink, h, w) {
    let top = h, bottom = -1, left = w, right = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (ink[y * w + x] > 0) {
          if (y < top) top = y;
          if (y > bottom) bottom = y;
          if (x < left) left = x;
          if (x > right) right = x;
        }
      }
    }
    const ch = bottom - top + 1, cw = right - left + 1;
    const out = new Uint8Array(ch * cw);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) out[y * cw + x] = ink[(top + y) * w + (left + x)];
    }
    return { data: out, h: ch, w: cw };
  }

  // 1-D area-resampling weights: for each output cell, which input cells overlap it and by how much.
  // Same idea as OpenCV's INTER_AREA when shrinking.
  function areaTable(src, dst) {
    const scale = src / dst;
    const table = [];
    for (let d = 0; d < dst; d++) {
      const start = d * scale, end = (d + 1) * scale;
      const entries = [];
      for (let s = Math.floor(start); s < Math.min(Math.ceil(end), src); s++) {
        const overlap = Math.min(end, s + 1) - Math.max(start, s);
        if (overlap > 1e-12) entries.push([s, overlap / scale]);
      }
      table.push(entries);
    }
    return table;
  }

  // Nearest-neighbour table, only used in the rare case an axis would be enlarged.
  function nearestTable(src, dst) {
    const table = [];
    for (let d = 0; d < dst; d++) table.push([[Math.min(src - 1, Math.floor((d * src) / dst)), 1]]);
    return table;
  }

  function resizeArea(img, dh, dw) {
    const { data, h, w } = img;
    const ty = dh <= h ? areaTable(h, dh) : nearestTable(h, dh);
    const tx = dw <= w ? areaTable(w, dw) : nearestTable(w, dw);
    // Resize rows first (horizontal), then columns (vertical).
    const tmp = new Float64Array(h * dw);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < dw; x++) {
        let acc = 0;
        for (const [s, wt] of tx[x]) acc += data[y * w + s] * wt;
        tmp[y * dw + x] = acc;
      }
    }
    const out = new Uint8Array(dh * dw);
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        let acc = 0;
        for (const [s, wt] of ty[y]) acc += tmp[s * dw + x] * wt;
        out[y * dw + x] = toUint8(acc);
      }
    }
    return { data: out, h: dh, w: dw };
  }

  // Step 5: long side -> 20, keep aspect ratio. Mirrors resize() in preprocessing.py.
  function resize(img) {
    const { h, w } = img;
    const ratio = Math.max(h, w) / BOX;
    let shortLeg = Math.ceil(Math.min(h, w) / ratio);
    shortLeg = Math.max(Math.min(shortLeg, BOX), 1);
    return h > w ? resizeArea(img, BOX, shortLeg) : resizeArea(img, shortLeg, BOX);
  }

  // Step 6: paste into the middle of a black 28x28 canvas.
  function padTo28(img) {
    const out = new Uint8Array(SIZE * SIZE);
    const top = Math.floor((SIZE - img.h) / 2), left = Math.floor((SIZE - img.w) / 2);
    for (let y = 0; y < img.h; y++) {
      for (let x = 0; x < img.w; x++) out[(top + y) * SIZE + (left + x)] = img.data[y * img.w + x];
    }
    return out;
  }

  // Step 7: shift so the centre of mass lands on (14, 14).
  function centerByMass(img) {
    let total = 0, sy = 0, sx = 0;
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const v = img[y * SIZE + x];
        total += v; sy += v * y; sx += v * x;
      }
    }
    const dy = roundHalfEven(14 - sy / total), dx = roundHalfEven(14 - sx / total);
    const out = new Uint8Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const ny = y + dy, nx = x + dx;
        if (ny >= 0 && ny < SIZE && nx >= 0 && nx < SIZE) out[ny * SIZE + nx] = img[y * SIZE + x];
      }
    }
    return out;
  }

  // Full pipeline. ink: Uint8Array (h*w), 0 = background.
  // Returns { x: Float64Array(784) in [0,1], image: Uint8Array(784) } or null for an empty drawing.
  function preprocess(ink, h, w) {
    if (!isNonEmpty(ink)) return null;
    const image = centerByMass(padTo28(resize(crop(ink, h, w))));
    const x = new Float64Array(SIZE * SIZE);
    for (let i = 0; i < x.length; i++) x[i] = image[i] / 255; // Step 8: normalize
    return { x, image };
  }

  // ---------- Model ----------

  // manifest: { params: [{name, shape, offset}] } ; buffer: ArrayBuffer of little-endian float32.
  // Architecture is inferred like load() in nn/serialization.py:
  // Dense -> ReLU -> Dense -> ... -> Dense (no activation after the last one), then softmax.
  function buildModel(manifest, buffer) {
    const all = new Float32Array(buffer);
    const get = (p) => all.subarray(p.offset, p.offset + p.shape.reduce((a, b) => a * b, 1));
    const byName = Object.fromEntries(manifest.params.map((p) => [p.name, p]));
    const layers = [];
    for (let i = 1; byName["W" + i]; i++) {
      const W = byName["W" + i], b = byName["b" + i];
      layers.push({ W: get(W), b: get(b), nIn: W.shape[0], nOut: W.shape[1] });
    }
    return { layers };
  }

  // Dense: z = a @ W + b   (W stored row-major, shape [nIn, nOut])
  function dense(a, layer) {
    const { W, b, nIn, nOut } = layer;
    const z = new Float64Array(nOut);
    for (let j = 0; j < nOut; j++) z[j] = b[j];
    for (let k = 0; k < nIn; k++) {
      const ak = a[k];
      if (ak === 0) continue; // most MNIST pixels are 0
      const row = k * nOut;
      for (let j = 0; j < nOut; j++) z[j] += ak * W[row + j];
    }
    return z;
  }

  function relu(z) {
    const out = new Float64Array(z.length);
    for (let i = 0; i < z.length; i++) out[i] = z[i] > 0 ? z[i] : 0;
    return out;
  }

  // Numerically stable softmax (subtract the max), same as softmax() in softmax_cross_entropy.py.
  function softmax(z) {
    let m = -Infinity;
    for (const v of z) if (v > m) m = v;
    const e = z.map((v) => Math.exp(v - m));
    let s = 0;
    for (const v of e) s += v;
    return e.map((v) => v / s);
  }

  function predictProba(model, x) {
    let a = x;
    model.layers.forEach((layer, i) => {
      a = dense(a, layer);
      if (i < model.layers.length - 1) a = relu(a);
    });
    return softmax(a);
  }

  const api = {
    SIZE, rgbaToInk, isNonEmpty, crop, resize, padTo28, centerByMass, preprocess,
    buildModel, predictProba, softmax,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Digit = api;
})(typeof window !== "undefined" ? window : globalThis);
