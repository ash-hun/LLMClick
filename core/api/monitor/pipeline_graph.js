// Draws a graph the API laid out in columns: nodes as elements, so they can be focused and read, edges as SVG behind them.

import { tile } from "./icon_set.js";
import { make } from "./page_text.js";

const WIDTH = 232, HEIGHT = 64, ACROSS = 60, DOWN = 14, PORT = 4, CORNER = 8, GAP = 8;

function element(name, attributes) {
  const made = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
}

// Across, down or up in the gap before the target, across again, with rounded corners.
function route(x, y, end, bottom) {
  const middle = end - ACROSS / 2, drop = bottom - y;
  if (Math.abs(drop) < 1) return `M${x} ${y}H${end}`;
  const corner = Math.min(CORNER, Math.abs(drop) / 2), turn = Math.sign(drop) * corner;
  return `M${x} ${y}H${middle - corner}Q${middle} ${y} ${middle} ${y + turn}V${bottom - turn}Q${middle} ${bottom} ${middle + corner} ${bottom}H${end}`;
}

// One tooltip for every node, outside the graphs: they scroll, and would cut it off.
const tip = make("div", "", { id: "node-tip", role: "tooltip", hidden: "" });
document.body.append(tip);

function explain(target) {
  const box = target instanceof Element ? target.closest(".node[data-about]") : null;
  tip.hidden = !box;
  if (!box) return;
  tip.replaceChildren(make("b", box.dataset.id), make("span", box.dataset.about));
  const node = box.getBoundingClientRect(), { width, height } = tip.getBoundingClientRect();
  const below = node.bottom + GAP + height <= innerHeight;
  tip.style.left = `${Math.max(GAP, Math.min(node.left, document.documentElement.clientWidth - width - GAP))}px`;
  tip.style.top = `${below ? node.bottom + GAP : node.top - GAP - height}px`;
}

// On the document, so that a node that is redrawn or gone cannot leave its tooltip behind.
document.addEventListener("pointerover", (event) => explain(event.target));
document.addEventListener("focusin", (event) => explain(event.target.matches(":focus-visible") ? event.target : null));
document.addEventListener("focusout", () => explain(null));
document.addEventListener("scroll", () => explain(null), { capture: true, passive: true });
document.addEventListener("keydown", (event) => { if (event.key === "Escape") explain(null); });

// `look(node)` says how a node is shown: { icon, text, share }; `onSelect(node)` gives what a click does, or null.
export function drawGraph(container, graph, { here, look, onSelect }) {
  if (!graph.nodes.length) return container.replaceChildren();
  const focused = container.contains(document.activeElement) ? document.activeElement.dataset.id : null;
  const columns = Map.groupBy(graph.nodes, (node) => node.column);
  const tallest = Math.max(...[...columns.values()].map((nodes) => nodes.length));
  const height = tallest * (HEIGHT + DOWN) - DOWN;
  const width = Math.max(...columns.keys()) * (WIDTH + ACROSS) + WIDTH;
  const place = new Map();
  for (const [column, nodes] of columns) {
    const top = (height - (nodes.length * (HEIGHT + DOWN) - DOWN)) / 2;
    nodes.forEach((node, row) => place.set(node.id, { node, x: column * (WIDTH + ACROSS), y: top + row * (HEIGHT + DOWN) }));
  }

  const canvas = document.createElement("div");
  canvas.className = "canvas";
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const svg = element("svg", { class: "edges", width, height, "aria-hidden": "true" });
  const ports = new Map();
  for (const { source, target } of graph.edges) {
    const from = place.get(source), to = place.get(target);
    const x = from.x + WIDTH, y = from.y + HEIGHT / 2, bottom = to.y + HEIGHT / 2;
    const finished = ["done", "cached"].includes(from.node.state);
    const kind = finished && to.node.state === "running" ? "live" : finished && ["done", "cached"].includes(to.node.state) ? "read" : "";
    svg.append(element("path", { class: kind, d: route(x, y, to.x, bottom) }));
    ports.set(`${x} ${y}`, [x + PORT, y]).set(`${to.x} ${bottom}`, [to.x - PORT, bottom]);
  }
  canvas.append(svg);

  for (const node of graph.nodes) {
    const selectable = onSelect(node), { icon, text, share } = look(node);
    const box = document.createElement(selectable ? "button" : "div");
    box.className = `node${node.id === here ? " here" : ""}${node.kind === "stage" && node.state === "running" ? " live" : ""}`;
    box.dataset.id = node.id;
    box.dataset.kind = node.kind;
    if (node.description) {
      box.dataset.about = node.description;
      box.tabIndex = 0;
      box.setAttribute("aria-describedby", tip.id);
    } else {
      box.title = node.id;
    }
    Object.assign(box.style, { left: `${place.get(node.id).x}px`, top: `${place.get(node.id).y}px`, width: `${WIDTH}px`, height: `${HEIGHT}px` });
    const words = document.createElement("div"), label = document.createElement("b"), status = document.createElement("small");
    label.textContent = node.label;
    status.textContent = text;
    if (node.state && node.state !== "unrecorded") {
      status.className = "state";
      status.dataset.state = node.state;
    }
    words.append(label, status);
    box.append(tile(icon), words);
    if (share !== null) {
      const bar = document.createElement("progress");
      bar.value = share;
      bar.setAttribute("aria-hidden", "true");   // the status text has the same number
      box.append(bar);
    }
    if (selectable) box.addEventListener("click", selectable);
    canvas.append(box);
  }
  // an edge that skips a column passes behind the node there, but its ends stay in front
  const ends = element("svg", { class: "ports", width, height, "aria-hidden": "true" });
  for (const [cx, cy] of ports.values()) ends.append(element("circle", { cx, cy, r: PORT }));
  canvas.append(ends);
  const { scrollLeft, scrollTop } = container;
  container.replaceChildren(canvas);
  container.scrollTo(scrollLeft, scrollTop);
  if (focused) [...canvas.querySelectorAll(".node")].find((box) => box.dataset.id === focused)?.focus();
}
