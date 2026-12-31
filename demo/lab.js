"use strict";

const byId = (id) => document.getElementById(id);
const examples = JSON.parse(byId("examples").textContent);
const weights = JSON.parse(byId("weights").textContent);
const editor = byId("history");
const policy = byId("policy");
const chart = byId("chart");
const channel = byId("channel");
const drafts = new Map();
const engines = new Map();
const pending = new Map();
let predictionId = 0;
const names = {
  series: "Time series",
  physics: "Physical trajectory",
  text: "Text",
  event: "Vote sequence",
};
const hints = {
  series:
    "Enter at least 128 ordered numbers as a JSON array. Each row may also contain several channels.",
  physics:
    "Enter at least 128 rows in time order. Each row holds the simultaneous coordinates of a state.",
  text: "Enter a text prefix. The model reads its last 64 UTF-8 bytes, including any trailing space.",
  event:
    "Enter at least 64 votes as a JSON array. Include share, gap_days and an optional question in each row.",
};
let kind = "series",
  request = null,
  answer = null,
  step = 12;

function format(value, precision = 3) {
  const v = Number(value);
  if (v === 0) return "0";
  if (Math.abs(v) >= 1e5 || Math.abs(v) < Math.pow(10, -precision))
    return v.toExponential(2);
  return v.toFixed(precision);
}
const pct = (v) => (100 * v).toFixed(1) + "%";
function displayByte(id) {
  if (id === 32) return "Space";
  if (id === 10) return "Newline";
  if (id >= 33 && id < 127) return String.fromCharCode(id);
  return "0x" + id.toString(16).padStart(2, "0").toUpperCase();
}
function node(tag, parent, text, cls) {
  const element = document.createElement(tag);
  if (cls) element.className = cls;
  if (text != null) element.textContent = text;
  parent.appendChild(element);
  return element;
}
function shape(parent, tag, attrs, label) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (label !== undefined) n.textContent = label;
  parent.appendChild(n);
  return n;
}
function axes(label) {
  chart.replaceChildren();
  const w = Math.max(220, chart.clientWidth);
  const h = window.innerWidth <= 460 ? 228 : 265;
  const svg = shape(chart, "svg", {
    viewBox: [0, 0, w, h].join(" "),
    role: "img",
    "aria-label": label,
  });
  return { svg, w, h };
}
function legend(entries) {
  const root = byId("legend");
  root.replaceChildren();
  for (const [type, label] of entries) {
    const row = node("span", root);
    node("i", row, null, type);
    node("span", row, label);
  }
}
function details(label, value, rows, note) {
  const root = byId("readout");
  root.replaceChildren();
  node("h2", root, label);
  node("strong", root, value);
  const list = node("dl", root);
  for (const [name, v] of rows) {
    const row = node("div", list);
    node("dt", row, name);
    node("dd", row, v);
  }
  if (note) node("div", root, note, "note");
  return root;
}
function describeForecast() {
  const c = Number(channel.value || 0);
  const values = answer.forecast[step - 1][c];
  const tail = request.values.at(-1);
  const last = Array.isArray(tail) ? tail[c] : tail;
  const root = details("Median at step +" + step, format(values[1]), [
    ["10th percentile", format(values[0])],
    ["90th percentile", format(values[2])],
    ["Last observed", format(last)],
  ]);
  const label = node("label", root, "Forecast step  +" + step);
  label.htmlFor = "step";
  const select = node("input", root);
  Object.assign(select, {
    type: "range",
    min: 1,
    max: 12,
    step: 1,
    value: step,
    id: "step",
  });
  select.addEventListener("input", () => {
    step = Number(select.value);
    const q = answer.forecast[step - 1][c];
    root.querySelector("h2").textContent = "Median at step +" + step;
    root.querySelector("strong").textContent = format(q[1]);
    const cells = root.querySelectorAll("dd");
    cells[0].textContent = format(q[0]);
    cells[1].textContent = format(q[2]);
    label.textContent = "Forecast step  +" + step;
    plot();
  });
  node("div", root, "Drag to inspect the forecast.", "note");
}

function plot() {
  const voting = kind === "event";
  const { svg, w, h } = axes(
    voting
      ? "Observed vote shares"
      : "Simulated or supplied history and model forecast",
  );
  const left = w > 450 ? 56 : 46,
    right = w - 12,
    top = 14,
    bottom = h - 32;
  const c = Number(channel.value || 0);
  const length = voting ? 64 : w > 510 ? 49 : 25;
  const observed = voting
    ? request.events.slice(-64).map((r) => r.share)
    : request.values
        .slice(-length)
        .map((row) => (Array.isArray(row) ? row[c] : row));
  const horizon = voting ? 0 : 12;
  const future = voting ? [] : answer.forecast.map((r) => r[c]);
  const values = [...observed, ...future.flat()];
  const a = voting ? 0 : Math.min(...values),
    b = voting ? 1 : Math.max(...values);
  const margin = voting ? 0 : Math.max((b - a) * 0.1, Math.abs(a) * 1e-9, 1e-8);
  const lo = a - margin,
    hi = b + margin;
  const x = (i) =>
    left + ((right - left) * (i + length - 1)) / (length - 1 + horizon);
  const y = (v) => top + (bottom - top) * (1 - (v - lo) / (hi - lo));
  const line = (x1, y1, x2, y2, stroke, dash = "") =>
    shape(svg, "line", { x1, y1, x2, y2, stroke, "stroke-dasharray": dash });
  const coords = (series, offset) =>
    series.map((v, i) => [x(i + offset), y(v)].join(",")).join(" ");
  const poly = (points, stroke) =>
    shape(svg, "polyline", {
      points,
      stroke,
      "stroke-width": 2.7,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
      fill: "none",
    });
  if (!voting)
    shape(svg, "rect", {
      x: x(0),
      y: top,
      width: right - x(0),
      height: bottom - top,
      fill: "#fff7ee",
      rx: 2,
    });
  const precision = hi - lo > 10 ? 1 : hi - lo > 1 ? 2 : 3;
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    line(
      left,
      y(v),
      right,
      y(v),
      i === 2 && voting ? "#abbcbf" : "#dae3e4",
      i === 2 && voting ? "4 4" : "",
    );
    const text = voting ? Math.round(v * 100) + "%" : format(v, precision);
    shape(
      svg,
      "text",
      {
        x: left - 9,
        y: y(v) + 4,
        "text-anchor": "end",
        ...(text.length > 6
          ? { textLength: left - 11, lengthAdjust: "spacingAndGlyphs" }
          : {}),
      },
      text,
    );
  }
  const ticks = voting
    ? [-63, -48, -32, -16, 0]
    : length === 49
      ? [-48, -36, -24, -12, 0, 6, 12]
      : [-24, -12, 0, 12];
  for (const t of ticks)
    shape(
      svg,
      "text",
      { x: x(t), y: h - 8, "text-anchor": t === horizon ? "end" : "middle" },
      t > 0 ? "+" + t : t === 0 ? "Now" : t,
    );
  poly(coords(observed, 1 - length), "#007568");
  if (voting) {
    observed.forEach((v, i) =>
      shape(svg, "circle", {
        cx: x(i + 1 - length),
        cy: y(v),
        r: w > 510 ? 2.4 : 1.5,
        fill: "white",
        stroke: "#007568",
        "stroke-width": 1.5,
      }),
    );
    return;
  }
  const forecast = (q) => [observed.at(-1), ...future.map((row) => row[q])];
  shape(svg, "polygon", {
    points:
      coords(forecast(0), 0) +
      " " +
      coords(forecast(2), 0).split(" ").reverse().join(" "),
    fill: "#ffcfaf",
    opacity: 0.85,
  });
  line(x(0), top, x(0), bottom, "#9baeb0", "4 4");
  poly(coords(forecast(1), 0), "#d95725");
  line(x(step), y(future[step - 1][1]), x(step), bottom, "#d95725", "3 4");
  shape(svg, "circle", {
    cx: x(0),
    cy: y(observed.at(-1)),
    r: 4.1,
    fill: "white",
    stroke: "#007568",
    "stroke-width": 2.5,
  });
  shape(svg, "circle", {
    cx: x(step),
    cy: y(future[step - 1][1]),
    r: 5,
    fill: "white",
    stroke: "#d95725",
    "stroke-width": 3,
  });
}

function textPlot() {
  const { svg, w, h } = axes(
    "Eight most likely next bytes and model probabilities",
  );
  const ranking = answer.probabilities
    .map((p, i) => ({ p, i }))
    .sort((a, b) => b.p - a.p);
  const peak = ranking[0].p;
  ranking.slice(0, 8).forEach(({ i, p }, j) => {
    const y = ((j + 0.5) * h) / 8;
    const width = ((w - 138) * p) / peak;
    shape(svg, "text", { x: 0, y: y + 4 }, displayByte(i));
    shape(svg, "rect", {
      x: 65,
      y: y - 8,
      width: w - 138,
      height: 16,
      rx: 3,
      fill: "#eff3f2",
    });
    shape(svg, "rect", {
      x: 65,
      y: y - 8,
      width,
      height: 16,
      rx: 3,
      fill: j === 0 ? "#d95725" : "#007568",
    });
    shape(svg, "text", { x: w - 3, y: y + 4, "text-anchor": "end" }, pct(p));
  });
  const top = ranking[0].i;
  details(
    "Most likely byte",
    displayByte(top),
    [
      ["Probability", pct(peak)],
      ["Byte value", String(top)],
      ["Top 8 combined", pct(ranking.slice(0, 8).reduce((s, r) => s + r.p, 0))],
    ],
    "A byte may be part of a longer UTF-8 character.",
  );
}

function draw() {
  if (!answer) return;
  const numerical = !!answer.forecast;
  channel.parentElement.hidden = !numerical || answer.forecast[0].length < 2;
  if (kind === "text") {
    byId("title").textContent = "Predict the next byte";
    byId("scope").textContent =
      "Text  /  " +
      Math.min(64, new TextEncoder().encode(request.text).length) +
      " context bytes";
    legend([
      ["", "Next-byte probability"],
      ["forecast", "Most likely"],
    ]);
    byId("caption").textContent =
      "The model scores 256 possible bytes. Spaces and punctuation affect the result.";
    textPlot();
  } else if (kind === "event") {
    byId("title").textContent = "Estimate the next vote";
    byId("scope").textContent = "Votes  /  64 observed events";
    legend([["", "Share of yeas among yeas and nays"]]);
    byId("caption").textContent =
      "The chart shows past shares. The model estimates the chance of a simple majority on the next vote.";
    plot();
    const p = answer.p_next_yea_gt_nay;
    details(
      "More yeas than nays",
      pct(p),
      [
        ["Other outcome", pct(1 - p)],
        ["Latest share", pct(request.events.at(-1).share)],
      ],
      "The result concerns aggregate vote counts. Procedural thresholds may differ.",
    );
  } else {
    byId("title").textContent = "Forecast the next 12 steps";
    byId("scope").textContent = names[kind] + "  /  128 observations";
    legend([
      ["", "History"],
      ["forecast", "Model median"],
      ["interval", "10th–90th percentiles"],
    ]);
    byId("caption").textContent =
      "Showing the last " +
      (chart.clientWidth > 510 ? 49 : 25) +
      " observations. The shaded range shows model quantiles without a coverage guarantee.";
    plot();
    describeForecast();
  }
}
function example() {
  const row = examples[kind];
  if (kind === "text") return row.text;
  const data = row.events || row.values;
  const unit = kind === "series" ? 8 : 1;
  const lines = [];
  for (let i = 0; i < data.length; i += unit)
    lines.push(
      data
        .slice(i, i + unit)
        .map((value) => JSON.stringify(value))
        .join(", "),
    );
  return "[\n  " + lines.join(",\n  ") + "\n]";
}
function status(message, error = false) {
  byId("status").className = error ? "error" : "";
  byId("status").textContent = message;
}
async function fetchKernel(id) {
  const spec = weights[id];
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 45000);
  try {
    const response = await fetch(spec.url, {
      mode: "same-origin",
      credentials: "omit",
      integrity: spec.integrity,
      signal: controller.signal,
    });
    if (!response.ok) throw new Error("Model unavailable");
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== spec.size) throw new Error("Incomplete model");
    engines.set(id, makeKernel({ ...spec, buffer }));
  } finally {
    clearTimeout(timer);
  }
}

async function predict() {
  const current = ++predictionId;
  const id = policy.value;
  const spec = weights[id];
  const loading = byId("loading");
  answer = null;
  byId("save").disabled = true;
  try {
    if (spec.url && !engines.has(id)) {
      byId("scope").textContent = names[kind];
      byId("title").textContent = "Loading model";
      byId("identity").textContent = "";
      byId("identity").title = "";
      channel.parentElement.hidden = true;
      byId("loading-message").textContent =
        policy.selectedOptions[0].text + " · " + (spec.size / 1e6).toFixed(1) + " MB";
      loading.hidden = false;
      status("Loading model weights. You can edit the input while you wait.");
      if (!pending.has(id)) {
        pending.set(id, fetchKernel(id).finally(() => pending.delete(id)));
      }
      await pending.get(id);
      // A different task or policy may have been selected during the download.
      if (current !== predictionId) return;
    }
    loading.hidden = true;
    const start = performance.now();
    const input = editor.value;
    request =
      kind === "text"
        ? { kind, text: input }
        : { kind, [kind === "event" ? "events" : "values"]: JSON.parse(input) };
    if (!engines.has(id)) engines.set(id, makeKernel(spec));
    const model = engines.get(id);
    answer = { ...model.predict(request), training_arm: id, seed: 17 };
    const prev = Number(channel.value) || 0;
    channel.replaceChildren();
    if (answer.forecast) {
      for (let i = 0; i < answer.forecast[0].length; i++) {
        const name =
          kind === "physics" && input === example()
            ? ["x", "y", "z"][i]
            : "Channel " + (i + 1);
        channel.add(new Option(name, String(i)));
      }
      channel.value = String(Math.min(prev, answer.forecast[0].length - 1));
    }
    byId("identity").textContent = "ID " + model.weight_id.slice(0, 12);
    byId("identity").title = model.weight_id;
    byId("source").textContent =
      input === example()
        ? kind === "physics"
          ? "Lorenz simulation"
          : kind === "text"
            ? "Example prefix"
            : "Synthetic example"
        : "Custom input";
    byId("save").disabled = false;
    draw();
    status(
      "Prediction complete in " +
        Math.round(performance.now() - start) +
        " ms. All computation stays on this device.",
    );
  } catch (err) {
    if (current !== predictionId) return;
    const unavailable = !loading.hidden;
    loading.hidden = true;
    answer = null;
    byId("save").disabled = true;
    byId("title").textContent = unavailable ? "Model unavailable" : "Check the input";
    byId("scope").textContent = names[kind];
    byId("source").textContent = editor.value === example() ? "Example" : "Custom input";
    byId("identity").textContent = "";
    byId("identity").title = "";
    channel.parentElement.hidden = true;
    chart.replaceChildren();
    byId("readout").textContent = unavailable
      ? "Check your connection and select Run prediction to retry."
      : "Edit the input or reset the example to try again.";
    byId("caption").textContent = "";
    legend([]);
    status(unavailable ? "The model could not load. Your input is still here." : err.message, true);
  }
}
function switchKind(k) {
  if (editor.value) drafts.set(kind, editor.value);
  kind = k;
  step = 12;
  channel.replaceChildren();
  document
    .querySelectorAll("[data-kind]")
    .forEach((btn) =>
      btn.setAttribute("aria-pressed", String(btn.dataset.kind === kind)),
    );
  editor.value = drafts.get(kind) ?? example();
  byId("input-label").textContent =
    kind === "text" ? "Text prefix" : "Input history";
  byId("hint").textContent = hints[kind];
  predict();
}
document
  .querySelectorAll("[data-kind]")
  .forEach((btn) =>
    btn.addEventListener("click", () => switchKind(btn.dataset.kind)),
  );
editor.addEventListener("input", () => {
  byId("save").disabled = true;
  byId("source").textContent = "Edited";
  status("Input changed. Run prediction to update the result.");
});
editor.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    predict();
  }
});
byId("run").addEventListener("click", predict);
policy.addEventListener("change", predict);
channel.addEventListener("change", draw);
byId("reset").addEventListener("click", () => {
  channel.replaceChildren();
  editor.value = example();
  step = 12;
  predict();
});
byId("about").addEventListener("click", () => byId("info").showModal());
byId("save").addEventListener("click", () => {
  if (!answer) return;
  const json = JSON.stringify(answer, null, 2) + "\n";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([json], { type: "application/json" }),
  );
  link.download = "gmdfm-" + kind + "-" + policy.value + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
let resizeFrame;
window.addEventListener("resize", () => {
  cancelAnimationFrame(resizeFrame);
  resizeFrame = requestAnimationFrame(draw);
});
switchKind("series");
