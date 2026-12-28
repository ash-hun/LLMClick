// One metric over the training steps: the values as logged, faint, under their exponential moving average.

import { make } from "./page_text.js";

const HEIGHT = 230, LEFT = 66, RIGHT = 14, TOP = 12, BOTTOM = 26, SMOOTHING = 0.9, ROWS = 4, TICKS = 4;

// A metric keeps its colour whatever else is logged beside it.
function hueOf(name) {
  if (name.startsWith("eval/")) return "aqua";
  return { loss: "orange", lr: "violet" }[name] ?? "blue";
}

const NAMES = { loss: "Loss", lr: "Learning Rate", grad_norm: "Grad Norm" };
const SHORT = { accuracy: "Acc", kl: "KL", logp: "LogP", nll: "NLL", mrr: "MRR" };

// `accuracy` -> "Metric (Acc)", `eval/loss` -> "Eval Loss": what every training logs has a name, the rest is the recipe's own metric.
export function titleOf(name) {
  if (name.startsWith("eval/")) return `Eval ${titleOf(name.slice(5))}`;
  const [first, ...rest] = name.split("/");
  const words = first.split("_").map((word) => SHORT[word] ?? word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
  return NAMES[name] ?? `Metric (${[words, ...rest].join("/")})`;
}

export function formatNumber(value) {
  if (value === null || value === undefined) return "없음";
  const size = Math.abs(value);
  return size !== 0 && (size < 0.001 || size >= 100000) ? value.toExponential(2) : String(Number(value.toFixed(4)));
}

function smoothed(points) {
  let sum = 0, weight = 0;
  return points.map(([step, value]) => {
    sum = SMOOTHING * sum + (1 - SMOOTHING) * value;
    weight = SMOOTHING * weight + (1 - SMOOTHING);  // without it the first values would lean towards zero
    return [step, sum / weight];
  });
}

const isExact = (name) => name === "lr" || name.startsWith("eval/");   // a schedule and a rare measurement have no noise to smooth away

// The number a metric is known by. One step says little about a noisy one, so that is its average, with the step beside it.
export function latestOf(name, points) {
  const [step, value] = points.at(-1);
  if (isExact(name) || points.length === 1) return { value, detail: name === "lr" ? "" : `스텝 ${step.toLocaleString()}` };
  let sum = 0, weight = 0;
  for (const [, each] of points) {
    sum = SMOOTHING * sum + (1 - SMOOTHING) * each;
    weight = SMOOTHING * weight + (1 - SMOOTHING);
  }
  return { value: sum / weight, detail: `이동 평균, 마지막 ${formatNumber(value)}` };
}

// More points than pixels: the lowest and highest of each pixel column keep every spike visible.
function thinned(points, pixels) {
  if (points.length <= pixels * 2) return points;
  const size = Math.ceil(points.length / pixels), kept = [];
  for (let start = 0; start < points.length; start += size) {
    let low = start, high = start;
    for (let i = start; i < Math.min(start + size, points.length); i++) {
      if (points[i][1] < points[low][1]) low = i;
      if (points[i][1] > points[high][1]) high = i;
    }
    kept.push(...[...new Set([low, high])].sort((a, b) => a - b).map((i) => points[i]));
  }
  return kept;
}

function element(name, attributes) {
  const made = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
}

// The grid, the numbers beside it and the scales from values to pixels.
function frame({ low, high, first, last, width, label, unit = "" }) {
  if (low === high) { low -= Math.abs(low) * 0.1 || 1; high += Math.abs(high) * 0.1 || 1; }
  const floor = HEIGHT - BOTTOM;
  const x = (step) => LEFT + (last === first ? 0.5 : (step - first) / (last - first)) * (width - LEFT - RIGHT);
  const y = (value) => TOP + (1 - (value - low) / (high - low)) * (floor - TOP);
  const svg = element("svg", { height: HEIGHT, viewBox: `0 0 ${width} ${HEIGHT}`, role: "img", "aria-label": label });
  for (let row = 0; row <= ROWS; row++) {
    const value = low + row / ROWS * (high - low);
    svg.append(element("line", { class: "grid", x1: LEFT, x2: width - RIGHT, y1: y(value), y2: y(value) }));
    const label = element("text", { x: LEFT - 8, y: y(value) + 4, "text-anchor": "end" });
    label.textContent = formatNumber(value);
    svg.append(label);
  }
  const ticks = [...new Set(Array.from({ length: TICKS + 1 }, (_, i) => Math.round(first + i / TICKS * (last - first))))];
  ticks.forEach((step, i) => {
    const anchor = ticks.length === 1 ? "middle" : i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle";
    const label = element("text", { x: x(step), y: HEIGHT - 6, "text-anchor": anchor });
    label.textContent = step.toLocaleString() + unit;
    svg.append(label);
  });
  const line = (values) => thinned(values, width).map(([step, value], i) => `${i ? "L" : "M"}${x(step).toFixed(1)} ${y(value).toFixed(1)}`).join("");
  return { svg, x, y, line, floor };
}

function range(points) {
  let low = Infinity, high = -Infinity;
  for (const [, value] of points) { low = Math.min(low, value); high = Math.max(high, value); }
  return { low, high };
}

function nearest(points, step) {
  let from = 0, to = points.length - 1;
  while (from < to) {   // the first point at or after `step`
    const middle = (from + to) >> 1;
    if (points[middle][0] < step) from = middle + 1; else to = middle;
  }
  return from > 0 && step - points[from - 1][0] < points[from][0] - step ? from - 1 : from;
}

// A line that follows the pointer and a box beside it, which `describe(step)` fills and answers with the step it is about.
function follow({ card, svg, x, floor }, { first, last, width }, describe) {
  const cross = element("line", { class: "cross", y1: TOP, y2: floor, visibility: "hidden" });
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  svg.append(cross);
  svg.addEventListener("pointermove", (event) => {
    const left = svg.getBoundingClientRect().left;
    const pointed = first + (event.clientX - left - LEFT) / (width - LEFT - RIGHT) * (last - first);
    const at = x(describe(tip, Math.min(last, Math.max(first, pointed))));
    cross.setAttribute("x1", at);
    cross.setAttribute("x2", at);
    cross.setAttribute("visibility", "visible");
    tip.hidden = false;
    const beside = at + left - card.getBoundingClientRect().left;
    const wanted = at > width / 2 ? beside - tip.offsetWidth - 12 : beside + 12;
    tip.style.left = `${Math.max(0, Math.min(card.clientWidth - tip.offsetWidth, wanted))}px`;   // long names stay inside the card
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  return tip;
}

// One card: the name and the latest value, the curve, and what its lines are.
export function chartCard(name, points, width) {
  const card = document.createElement("section");
  card.className = "chart";
  card.dataset.hue = hueOf(name);
  const head = document.createElement("div"), title = document.createElement("h3"), latest = document.createElement("b");
  head.className = "ends";
  title.textContent = titleOf(name);
  latest.textContent = formatNumber(latestOf(name, points).value);
  head.append(title, latest);

  const sparse = name.startsWith("eval/") || points.length === 1;
  const exactly = sparse || isExact(name);
  const average = exactly ? points : smoothed(points);
  const first = points[0][0], last = points.at(-1)[0];
  const { svg, x, y, line, floor } = frame({ ...range(points), first, last, width,
    label: `${titleOf(name)}: ${first}스텝 ${formatNumber(points[0][1])}, ${last}스텝 ${formatNumber(points.at(-1)[1])}` });

  const curve = line(average), shade = `shade-${name.replace(/\W/g, "-")}`;
  const gradient = element("linearGradient", { id: shade, x1: 0, x2: 0, y1: 0, y2: 1 });
  gradient.append(element("stop", { offset: "0" }), element("stop", { offset: "1", "stop-opacity": "0" }));
  svg.append(gradient);
  if (points.length > 1) svg.append(element("path", { class: "area", fill: `url(#${shade})`, d: `${curve}L${x(last)} ${floor}L${x(first)} ${floor}Z` }));
  if (!exactly) svg.append(element("path", { class: "raw", d: line(points) }));
  svg.append(element("path", { class: "smooth", d: curve }));
  for (const [step, value] of sparse && points.length <= 60 ? points : [average.at(-1)]) svg.append(element("circle", { cx: x(step), cy: y(value), r: 4.5 }));

  const exact = make("b", ""), rest = make("span", "");
  const tip = follow({ card, svg, x, floor }, { first, last, width }, (box, step) => {
    const at = nearest(points, step);
    exact.textContent = formatNumber(points[at][1]);
    rest.textContent = `${points[at][0].toLocaleString()}스텝${exactly ? "" : `, 이동 평균 ${formatNumber(average[at][1])}`}`;
    box.replaceChildren(exact, rest);
    return points[at][0];
  });

  const legend = document.createElement("p");
  legend.className = "legend";
  for (const [text, kind] of exactly ? [] : [["기록한 값", "faint"], ["이동 평균", ""]]) {
    const entry = document.createElement("span");
    entry.textContent = text;
    entry.className = kind;
    legend.append(entry);
  }
  card.append(head, svg, legend, tip);
  return card;
}

// One metric of several runs: a smoothed line each, over steps or over the share of the training done.
export function overlayCard(name, runs, width, byShare) {
  const card = make("section", "", { class: "chart overlay" }), head = make("div", "", { class: "ends" });
  head.append(make("h3", titleOf(name)), make("small", isExact(name) ? "" : "이동 평균"));
  const lines = runs.map(({ label, hue, points, total }) => {
    const values = isExact(name) ? points : smoothed(points);
    return { label, hue, points: byShare ? values.map(([step, value]) => [100 * step / total, value]) : values };
  });
  const ranges = lines.map((each) => range(each.points));
  const first = byShare ? 0 : Math.min(...lines.map((each) => each.points[0][0]));
  const last = byShare ? 100 : Math.max(...lines.map((each) => each.points.at(-1)[0]));
  const { svg, x, y, line, floor } = frame({ low: Math.min(...ranges.map((each) => each.low)), high: Math.max(...ranges.map((each) => each.high)), first, last, width,
    label: `${titleOf(name)}: ${lines.map((each) => `${each.label} ${formatNumber(each.points.at(-1)[1])}`).join(", ")}`, unit: byShare ? "%" : "" });
  for (const { hue, points } of lines) {
    const [step, value] = points.at(-1);
    svg.append(element("path", { class: "smooth", "data-hue": hue, d: line(points) }), element("circle", { "data-hue": hue, cx: x(step), cy: y(value), r: 4.5 }));
  }
  const tip = follow({ card, svg, x, floor }, { first, last, width }, (box, step) => {
    box.replaceChildren(make("span", byShare ? `${step.toFixed(1)}%` : `${Math.round(step).toLocaleString()}스텝`), ...lines.map(({ label, hue, points }) => {
      const row = make("div", "", { class: "swatch", "data-hue": hue });
      row.append(make("b", step > points.at(-1)[0] ? "없음" : formatNumber(points[nearest(points, step)][1])), make("span", label));
      return row;
    }));
    return step;
  });
  card.append(head, svg, tip);
  return card;
}
