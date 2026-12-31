/* GMDFM local inference. Exact exported float32 weights and no external library.
   Direct implementation of src/gmdfm/model.py, src/gmdfm/features.py and src/gmdfm/predict.py. */
"use strict";
function makeKernel(spec) {
  const D = 128,
    T = 64,
    H = 12,
    F = Float32Array,
    exp = Math.exp,
    sqrt = Math.sqrt;
  const weights = Object.create(null);
  let buffer = spec.buffer;
  if (!buffer) {
    const bytes = atob(spec.f32);
    const storage = new Uint8Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) storage[i] = bytes.charCodeAt(i);
    buffer = storage.buffer;
  }
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1)
    throw Error("A little-endian device is required");
  for (const [k, [offset, n]] of Object.entries(spec.entries))
    weights[k] = new F(buffer, 4 * offset, n);
  const W = weights;
  const vec = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const sig = (x) => 1 / (1 + exp(-x)),
    softplus = (x) => Math.max(0, x) + Math.log1p(exp(-Math.abs(x)));
  function gelu(x) {
    // erf approximation for the input projection
    const z = Math.abs(x) / Math.SQRT2,
      t = 1 / (1 + 0.3275911 * z);
    const r =
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
        t +
        0.254829592) *
      t *
      exp(-z * z);
    return 0.5 * x * (x < 0 ? r : 2 - r);
  }
  function linear(x, id) {
    const a = W[id + ".weight"],
      b = W[id + ".bias"],
      n = x.length,
      m = a.length / n;
    const y = new F(m);
    for (let i = 0, p = 0; i < m; i++) {
      let v = b ? b[i] : 0;
      for (let j = 0; j < n; j++) v += x[j] * a[p++];
      y[i] = v;
    }
    return y;
  }
  function norm(x, id) {
    let avg = 0,
      s = 0;
    for (let j = 0; j < D; j++) avg += x[j];
    avg /= D;
    for (let j = 0; j < D; j++) {
      const a = x[j] - avg;
      s += a * a;
    }
    const inv = 1 / sqrt(s / D + 1e-5),
      k = W[id + ".weight"],
      b = W[id + ".bias"],
      r = new F(D);
    for (let j = 0; j < D; j++) r[j] = (x[j] - avg) * inv * k[j] + b[j];
    return r;
  }
  function add(x, y, at = 0) {
    for (let i = 0; i < x.length; i++) x[i] += y[i + at];
    return x;
  }
  function latent(rows, kind) {
    const n = rows.length;
    if (n < 1 || n > T) throw Error("Unsupported context length");
    let x = rows.map((v, i) =>
      norm(add(add(v, W.kind, D * kind), W.pos, D * i), "norm_in"),
    );
    for (let l = 0; l < 4; l++) {
      const k = "blocks." + l + ".",
        v = x.map((a) => linear(norm(a, k + "pre"), k + "qkv"));
      for (let i = 0; i < n; i++) {
        const ctx = new F(D),
          att = new Float64Array(i + 1);
        for (let h = 0; h < 4; h++) {
          const start = h * 32,
            end = start + 32;
          let hi = -Infinity,
            tot = 0;
          for (let t = 0; t <= i; t++) {
            let z = 0;
            for (let j = start; j < end; j++) z += v[i][j] * v[t][D + j];
            z *= 1 / Math.sqrt(32);
            if (z > hi) hi = z;
            att[t] = z;
          }
          for (let t = 0; t <= i; t++) {
            const a = exp(att[t] - hi);
            att[t] = a;
            tot += a;
          }
          for (let j = start; j < end; j++) {
            let z = 0;
            for (let t = 0; t <= i; t++) z += att[t] * v[t][2 * D + j];
            ctx[j] = z / tot;
          }
        }
        add(x[i], linear(ctx, k + "out"));
        const g = linear(norm(x[i], k + "mid"), k + "ff.0");
        for (let j = 0; j < g.length; j++) {
          const z = g[j];
          g[j] =
            0.5 *
            z *
            (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)));
        }
        add(x[i], linear(g, k + "ff.2"));
      }
    }
    return norm(x[n - 1], "norm_out");
  }
  function next(input) {
    const b = Array.from(input).slice(-T);
    if (!b.length) throw Error("Enter a text prefix");
    const rows = b.map((z) => W["byte.weight"].slice(z * D, (z + 1) * D));
    const a = linear(latent(rows, 0), "read_text"),
      m = Math.max(...a);
    const p = Array.from(a, (v) => exp(v - m)),
      sum = p.reduce((a, b) => a + b, 0);
    return p.map((y) => y / sum);
  }
  const enc = new TextEncoder(),
    alpha = "abcdefghijklmnopqrstuvwxyz0123456789 ";
  function event(rows) {
    if (rows.length < 64) throw Error("Supply at least 64 past votes");
    return sig(
      linear(
        latent(
          rows.slice(-64).map((r) => {
            const t = r.share,
              g = r.gap_days;
            if (
              !Number.isFinite(t) ||
              !Number.isFinite(g) ||
              t < 0 ||
              t > 1 ||
              g < 0
            )
              throw Error(
                "Each share must lie between 0 and 1. Use nonnegative gaps.",
              );
            const v = 2 * t - 1;
            const u = new F([
              v,
              t > 0.5 ? 1 : -1,
              Math.abs(v),
              Math.min(5, Math.log1p(g)) / 2,
              g === 0 ? 1 : 0,
              t >= 0.95 ? 1 : 0,
            ]);
            const bag = new F(alpha.length),
              words = new F(D);
            for (const c of enc
              .encode((r.question || "").toLowerCase())
              .slice(0, 160)) {
              const ii = alpha.indexOf(String.fromCharCode(c));
              bag[ii < 0 ? 36 : ii]++;
            }
            const s = Math.max(1e-8, Math.hypot(...bag));
            for (let j = 0; j < bag.length; j++)
              if (bag[j]) {
                const t = bag[j] / s;
                const off = alpha.charCodeAt(j) * D;
                for (let i = 0; i < D; i++)
                  words[i] += t * W["byte.weight"][off + i];
              }
            return add(linear(u, "event"), linear(words, "words"));
          }),
          2,
        ),
        "read_evt",
      )[0],
    );
  }
  function continuous(input) {
    if (!Array.isArray(input) || input.length < 128)
      throw Error("Supply at least 128 consecutive values");
    const rows = input.slice(-128).map((r) => (Array.isArray(r) ? r : [r]));
    const d = rows[0].length;
    if (
      d < 1 ||
      d > 16 ||
      rows.some(
        (r) =>
          r.length !== d ||
          r.some((v) => !Number.isFinite(v) || Math.abs(v) > 1e15),
      )
    )
      throw Error(
        "Use 1 to 16 finite values per row with magnitudes up to 1e15.",
      );
    const features = vec(d, (j) => {
      const y = rows.map((r) => r[j] - rows[0][j]);
      const dif = y.map((v, i) => (i ? v - y[i - 1] : 0));
      return vec(64, (t) => {
        const i = t + 64;
        let mu = 0,
          dev = 0,
          ss = 0;
        for (let u = i - 63; u <= i; u++) {
          mu += y[u];
          ss += dif[u] * dif[u];
        }
        mu /= 64;
        for (let u = i - 63; u <= i; u++) dev += (y[u] - mu) ** 2;
        const s = Math.max(1e-6, sqrt(dev / 64)),
          r = Math.max(1e-6, sqrt(ss / 64));
        const a = dif[i] - dif[i - 1],
          jerk = a - dif[i - 1] + dif[i - 2];
        const f = [
          (y[i] - mu) / s,
          dif[i] / s,
          a / s,
          dif[i] / r,
          a / r,
          jerk / r,
          r / s,
          ...[3, 6, 12, 24].map((u) => (y[i] - y[i - u]) / s),
          1,
        ];
        const lag = [24, 48].flatMap((j) =>
          vec(H, (h) => (y[i - j + h + 1] - y[i]) / s),
        );
        return { f, lag, s };
      });
    });
    const values = features.map((c, j) => {
      const obs = c.map(({ f, lag }, i) => {
        const avg = new Array(12).fill(0),
          spread = new Array(12).fill(0);
        if (d > 1)
          for (let l = 0; l < d; l++)
            if (l !== j)
              for (let z = 0; z < 12; z++)
                avg[z] += features[l][i].f[z] / (d - 1);
        if (d > 2) {
          for (let l = 0; l < d; l++)
            if (l !== j)
              for (let z = 0; z < 12; z++)
                spread[z] += (features[l][i].f[z] - avg[z]) ** 2 / (d - 1);
          for (let z = 0; z < 12; z++) spread[z] = sqrt(spread[z]);
        }
        return new F(
          [...f, ...avg, ...spread, ...lag].map((t) =>
            Math.max(-15, Math.min(15, t)),
          ),
        );
      });
      const z = latent(
        obs.map((v, i) => {
          const pos = linear(linear(v, "value.0").map(gelu), "value.2");

          return pos;
        }),
        1,
      );

      const pred = linear(z, "read_cont"),
        gate = linear(z, "anchor"),
        o = obs[63];
      const s = c[63].s,
        last = rows[127][j];
      return vec(H, (h) => {
        const amp = Math.min(1, 0.03 + (h + 1) * o[6]),
          q = sig(gate[H + h]);
        const m =
          amp * pred[h] + sig(gate[h]) * (q * o[36 + h] + (1 - q) * o[48 + h]);
        return [
          m - amp * softplus(pred[H + h]),
          m,
          m + amp * softplus(pred[2 * H + h]),
        ].map((u) => u * s + last);
      });
    });
    return vec(H, (h) => vec(d, (j) => values[j][h]));
  }
  function predict(req) {
    const base = { weight_id: spec.weight_id, kind: req.kind };
    if (req.kind === "series" || req.kind === "physics")
      return {
        ...base,
        quantiles: [0.1, 0.5, 0.9],
        forecast: continuous(req.values),
      };
    if (req.kind === "event") {
      if (
        !Array.isArray(req.events) ||
        req.events.some(
          (row) => !row || typeof (row.question ?? "") !== "string",
        )
      )
        throw Error(
          "Supply a list of events with an optional question string.",
        );
      return { ...base, p_next_yea_gt_nay: event(req.events) };
    }
    if (req.kind === "text" && typeof req.text === "string")
      return { ...base, probabilities: next(enc.encode(req.text)) };
    throw Error("Use series, physics, text or event.");
  }
  return Object.freeze({ predict, weight_id: spec.weight_id });
}
if (typeof module !== "undefined") module.exports = { makeKernel };
