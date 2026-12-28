// The monitor page: polls the run API, keeps one run selected, and only draws what the server worked out.
// Everything from the server enters the page through textContent: names, notes, logs and errors may hold model output.

import { drawGraph } from "./pipeline_graph.js";
import { chartCard, formatNumber, latestOf, titleOf } from "./metric_chart.js";
import { OTHERS, showComparison } from "./comparison_view.js";
import { clock, dateTime, day, duration, hint, make } from "./page_text.js";
import { icon, kindOf, tile } from "./icon_set.js";

const RUNS_EVERY = 2000, GPUS_EVERY = 10000, TIMEOUT = 10000, STATS = 6;
const LATE = 3 * RUNS_EVERY, RECENT = 24 * 3600 * 1000;
const STATES = {
  running: "실행 중", waiting: "다른 실행을 기다림", done: "완료", cached: "재사용", failed: "실패",
  cancelled: "취소됨", died: "프로세스 종료됨", lost: "응답 없음", stalled: "정체 의심", unknown: "알 수 없음", pending: "대기", unrecorded: "예전 실행", incomplete: "미완료",
};
const FINISHED = new Set(["done", "cached"]);
const ACTIVE = new Set(["running", "waiting"]);
const BROKEN = new Set(["failed", "died", "lost"]);
const KINDS = { data: "데이터", train: "학습", evaluation: "평가", export: "내보내기" };
const BADGES = { finished: "완료", active: "진행 중", error: "에러" };
const FILE_TIMES = "실행 기록이 없어 파일 시각으로 표시. 여러 번 실행했으면 처음 시작과 마지막 저장 시각";
const at = (id) => document.getElementById(id);

let selected = null;       // the run whose details are shown
let compared = null;       // or the experiments set side by side, the baseline first
let previous = { run: null, compared: null };   // what each tab showed last
let readings = new Map();  // what was read of their curves, by experiment
let byShare = false;       // whether their curves run over the share of the training instead of steps
let opened = null;         // the grouped stage whose members are listed
let steps = freshSteps();
let latest = null;         // the last answer about the selected run
let recipes = new Map();   // by experiment, to draw a neighbour as what it is
let listed = [];           // the last list of runs
let toggled = new Map();   // groups of the list the user opened or closed
let received = null;       // when the server last answered, by this computer's clock
let offline = null;        // why it does not answer; what it said before is then old, not wrong
let requests = false;      // whether the log shows HTTP requests
let polling = false, again = false;
let drawn = new Map();     // what each part shows, to redraw only what changed

class NeedsToken extends Error {}
class Missing extends Error {}

function freshSteps(experiment = null, startedAt = null) {
  return { experiment, startedAt, offset: 0, series: new Map() };
}

function changed(part, value) {
  const text = JSON.stringify(value);
  if (drawn.get(part) === text) return false;
  drawn.set(part, text);
  return true;
}

function percent(run) {
  return run.total ? `${Math.floor(100 * run.done / run.total)}%` : "";
}

async function get(path) {
  const token = sessionStorage.getItem("token");
  const answer = await fetch(path, { headers: token ? { Authorization: `Bearer ${token}` } : {}, signal: AbortSignal.timeout(TIMEOUT) });
  if (answer.status === 401) throw new NeedsToken();
  if (answer.status === 404) throw new Missing();
  if (!answer.ok) throw new Error(`서버 오류 ${answer.status}`);
  return answer.json();
}

function fold(folded) {
  at("runs").hidden = folded;
  document.querySelector("main").dataset.folded = folded;
  at("fold").setAttribute("aria-expanded", !folded);
  at("fold").title = folded ? "실행 목록 펼치기" : "실행 목록 접기";
}

function readAddress() {
  const asked = new URLSearchParams(location.search);
  selected = asked.get("run");
  compared = asked.has("compare") ? [...new Set([asked.get("compare"), ...asked.getAll("with")])].filter(Boolean).slice(0, OTHERS + 1) : null;
}

function leave() {
  if (selected) previous.run = selected;
  if (compared?.length) previous.compared = compared;
}

function reset() {
  at("tab-monitor").setAttribute("aria-current", compared ? "false" : "page");
  at("tab-compare").setAttribute("aria-current", compared ? "page" : "false");
  opened = latest = null;
  steps = freshSteps();
  readings = new Map();
  drawn = new Map();
}

function select(experiment) {
  if (experiment !== selected) history.pushState(null, "", `?run=${encodeURIComponent(experiment)}`);
  leave();
  [selected, compared] = [experiment, null];
  toggled.set(listed.find((run) => run.experiment === experiment)?.group, true);   // shown even if its group was closed, and left open afterwards
  reset();
  poll();
}

function comparisonAddress([baseline = "", ...others]) {
  return `?${new URLSearchParams([["compare", baseline], ...others.map((name) => ["with", name])])}`;
}

function compare(experiments) {
  history.pushState(null, "", comparisonAddress(experiments));
  leave();
  [selected, compared] = [null, experiments];
  reset();
  poll();
}

const comparable = () => listed.filter((run) => listed.some((other) => other.recipe === run.recipe && other.experiment !== run.experiment));

// A first guess the page lets the user change: the run looked at last when it has scores, or else a training, beside one of the same work.
function firstComparison() {
  const runs = comparable(), scored = runs.filter((run) => run.finished && kindOf(run.recipe) !== "data" && run.recipe !== "evaluation_compare");
  const baseline = scored.find((run) => run.experiment === previous.run) ?? scored.find((run) => kindOf(run.recipe) === "train") ?? scored[0] ?? runs[0];
  if (!baseline) return [];
  const others = runs.filter((run) => run.recipe === baseline.recipe && run !== baseline);
  return [baseline, others.find((run) => run.group === baseline.group && run.finished) ?? others[0]].map((run) => run.experiment);
}

function openMonitor() {
  if (!compared) return;
  leave();
  if (previous.run) return select(previous.run);
  history.pushState(null, "", location.pathname);
  readAddress();
  reset();
  poll();
}

// What to call a run now: without a connection nobody knows whether an active one still is.
function stateOf(run) {
  if (offline && ACTIVE.has(run.state)) return "unknown";
  if (run.state === "unrecorded") return run.finished ? "done" : "incomplete";   // it may have failed or been stopped: nothing says which
  return run.stalled ? "stalled" : run.state;
}

function badgeOf(run) {
  const state = stateOf(run);
  return BROKEN.has(state) ? "error" : ACTIVE.has(state) ? "active" : state === "done" ? "finished" : "other";
}

function needsAttention(run) {
  return run.stalled || run.state === "lost" || BROKEN.has(run.state) && Date.now() - new Date(run.ended_at) < RECENT;
}

// A run that needs watching: its state, and how far it is.
function watched(run) {
  const words = document.createElement("div"), state = stateOf(run);
  words.append(make("strong", run.experiment));
  if (run.state === "running") {
    const left = run.remaining_seconds === null ? "" : `, 약 ${duration(run.remaining_seconds)} 남음`;
    const more = state === "running" ? left : `, ${STATES[state]}`;
    words.append(make("small", `${run.current ?? "시작 중"} ${percent(run)}${more}`, { class: "state", "data-state": state }));
    if (run.total) words.append(make("progress", "", { value: run.done / run.total, "aria-hidden": "true" }));
  } else {
    words.append(make("small", STATES[state] + (run.ended_at ? `, ${day(run.ended_at)}` : ""), { class: "state", "data-state": state }));
  }
  return [words];
}

function runList(runs, content, kind = "") {
  const list = make("ul", "", { class: kind });
  runs.forEach((run) => {
    const button = make("button", "", { title: `${run.experiment}\n${run.recipe}, ${STATES[stateOf(run)]}`, "data-key": run.experiment, "aria-current": run.experiment === selected });
    const picture = tile(kindOf(run.recipe)), badge = make("span", "", { class: "badge", "data-badge": badgeOf(run), role: "img", "aria-label": STATES[stateOf(run)] });
    badge.append(icon(badgeOf(run)));
    picture.append(badge);
    button.append(picture, ...content(run));
    button.addEventListener("click", () => select(run.experiment));
    const item = document.createElement("li");
    item.append(button);
    list.append(item);
  });
  return list;
}

function heading(title, count) {
  const made = make("h2", title);
  made.append(make("span", count));
  return made;
}

// The group of the selected run is open unless the user closed it.
function isOpen(group, runs) {
  return toggled.get(group) ?? runs.some((run) => run.experiment === selected || compared?.includes(run.experiment));
}

function groupParts(group, runs) {
  const open = isOpen(group, runs), here = runs.some((run) => run.experiment === selected);
  const button = make("button", "", { class: here ? "group here" : "group", "aria-expanded": open, "data-key": `group ${group}`, title: group });
  const all = listed.filter((run) => run.group === group);   // those listed further up count too
  const words = document.createElement("div"), kinds = Map.groupBy(all, (run) => KINDS[kindOf(run.recipe)]);
  words.append(make("strong", group), make("small", [...Object.values(KINDS).filter((kind) => kinds.has(kind)).map((kind) => `${kind} ${kinds.get(kind).length}`), day(runs[0].ended_at).slice(0, 5)].join(", ")));
  const tallies = ["active", "error"].map((badge) => [badge, all.filter((run) => badgeOf(run) === badge).length]).filter(([, count]) => count);
  button.append(icon("chevron"), words, ...tallies.map(([badge, count]) => make("span", `${BADGES[badge]} ${count}`, { class: "tally", "data-badge": badge })), make("span", all.length, { class: "count" }));
  button.addEventListener("click", () => { toggled.set(group, !open); showRuns(listed); });
  if (!open) return [button];
  return [button, runList(runs, (run) => {
    const badge = badgeOf(run), about = document.createElement("div");
    about.append(make("strong", run.experiment), make("small", run.task_type));
    return [about, make("small", badge === "finished" ? day(run.ended_at).slice(0, 5) : BADGES[badge] ?? STATES[stateOf(run)], { "data-badge": badge })];
  }, "members")];
}

function showRuns(runs) {
  if (!changed("runs", [runs, selected, compared, offline !== null, [...toggled]])) return;
  const nav = at("runs"), { scrollTop } = nav;
  const focused = nav.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  const parts = [], rest = runs.filter((run) => !ACTIVE.has(run.state) && !needsAttention(run));
  for (const [title, some] of [["확인 필요", runs.filter(needsAttention)], ["실행 중", runs.filter((run) => ACTIVE.has(run.state) && !needsAttention(run))]]) {
    if (some.length) parts.push(heading(title, some.length), runList(some, watched));
  }
  const grouped = Map.groupBy(rest, (run) => run.group);   // the latest run comes first, so the latest group does too
  if (grouped.size && parts.length) parts.push(heading("Category", grouped.size));   // alone it needs no name
  for (const [group, members] of grouped) parts.push(...groupParts(group, members));
  nav.replaceChildren(...parts);
  nav.scrollTop = scrollTop;
  if (focused) [...nav.querySelectorAll("button")].find((button) => button.dataset.key === focused)?.focus();
}

function showGraphs(run) {
  at("experiments-section").hidden = run.experiments.nodes.length === 0;
  if (changed("experiments", [run.experiments, run.experiments.nodes.map((node) => recipes.get(node.id))])) {
    drawGraph(at("experiments"), run.experiments, {
      here: run.experiment,
      look: (node) => ({ icon: node.kind === "file" ? "file" : kindOf(recipes.get(node.id) ?? ""), share: null,
                         text: node.kind === "file" ? "파일" : node.state === "unrecorded" ? recipes.get(node.id) ?? STATES.unrecorded : STATES[node.state] }),
      onSelect: (node) => node.kind === "experiment" && node.id !== run.experiment ? () => select(node.id) : null,
    });
  }
  if (changed("stages", [run.stages, run.state === "running" && percent(run), opened])) {
    const finished = (stages) => stages.filter((stage) => FINISHED.has(stage.state)).length;
    const all = run.stages.nodes.flatMap((node) => node.members.length ? node.members : [node]);
    at("stages-count").textContent = run.state === "unrecorded" ? "" : `${finished(all)}/${all.length} 완료`;
    drawGraph(at("stages"), run.stages, {
      here: null,
      look: (node) => {
        const counted = node.members.length > 0, busy = !counted && node.id === run.current && node.state === "running" && run.total;
        const share = counted ? finished(node.members) / node.members.length : busy ? run.done / run.total : null;
        return { icon: "stage", share, text: `${STATES[node.state]}${counted ? ` ${finished(node.members)}/${node.members.length}` : busy ? ` ${percent(run)}` : ""}` };
      },
      onSelect: (node) => node.members.length ? () => { opened = opened === node.id ? null : node.id; showGraphs(run); } : null,
    });
    const members = run.stages.nodes.find((node) => node.id === opened)?.members ?? [];
    at("members").hidden = members.length === 0;
    at("members").replaceChildren(...members.map((member) => {
      const item = document.createElement("li");
      item.title = member.id;
      item.append(make("span", member.id), make("span", STATES[member.state], { class: "state", "data-state": member.state }));
      return item;
    }));
  }
}

function facts(rows) {
  return rows.map(([name, value]) => {
    const row = document.createElement("div");
    row.append(make("dt", name), make("dd", value, { title: value }));
    return row;
  });
}

function showProgress(run) {
  const known = Boolean(run.total), done = run.state === "done", active = ACTIVE.has(run.state);
  at("progress").hidden = run.state === "unrecorded";
  at("bar").hidden = !known && !done;
  at("bar").value = done ? 1 : known ? run.done / run.total : 0;
  at("bar").className = active || done ? "" : "stopped";
  const count = known ? `${run.done.toLocaleString()} / ${run.total.toLocaleString()}` : "";
  at("progress-title").textContent = done ? "모든 단계 완료" : [run.current ?? "시작 중", count].filter(Boolean).join("  ");
  at("percent").textContent = done ? "100%" : percent(run);
  at("note").hidden = !active || !run.note;
  at("note").lastElementChild.textContent = run.note;
  const rows = [];
  if (run.elapsed_seconds !== null && !run.ended_at) rows.push(["이 단계 경과", duration(run.elapsed_seconds)]);
  if (run.state === "running" && known) {
    const left = run.remaining_seconds;
    rows.push(["남은 시간", left === null ? "계산 중" : `약 ${duration(left)}, ${clock(new Date(Date.now() + left * 1000))} 예상`]);
    if (run.rate) rows.push(["속도", run.rate >= 1 ? `초당 ${formatNumber(Number(run.rate.toFixed(1)))}` : `하나에 ${(1 / run.rate).toFixed(1)}초`]);
  }
  if (active) rows.push(["마지막 진행", `${duration(run.seconds_since_progress)} 전`]);
  at("pace").replaceChildren(...facts(rows));
}

// Loss first, then what is measured on held-out rows, then the rest as logged.
function metricNames() {
  const rank = (name) => name === "loss" ? 0 : name === "eval/loss" ? 1 : name === "lr" ? 2 : 3;
  return [...steps.series.keys()].sort((a, b) => rank(a) - rank(b));
}

// When it ran and what it measured, in one row.
function showStats(run) {
  const old = run.state === "unrecorded", over = run.state === "died" ? "마지막 신호" : "종료";
  const rows = [["시작", run.started_at ? dateTime(run.started_at) : "기록 없음", "", old], [over, run.ended_at ? dateTime(run.ended_at) : STATES[stateOf(run)], "", old]];
  // an old experiment may have been run several times, so what lies between the two is not how long it took
  if (run.ended_at && run.elapsed_seconds !== null) rows.push(["걸린 시간", duration(run.elapsed_seconds), "", false]);
  for (const name of metricNames().slice(0, STATS)) {
    const { value, detail } = latestOf(name, steps.series.get(name));
    rows.push([titleOf(name), formatNumber(value), detail, false]);
  }
  if (!changed("stats", rows)) return;   // an open hint stays open
  at("stats").replaceChildren(...rows.map(([name, value, detail, hinted]) => {
    const row = document.createElement("div"), label = make("dt", name);
    if (hinted) label.append(hint(FILE_TIMES));
    row.append(label, make("dd", value), make("small", detail));
    return row;
  }));
}

function troubleOf(run) {
  if (run.state === "failed") return `${run.current ?? "시작"} 단계에서 실패\n${run.error}`;
  if (run.state === "died") return `${run.current ?? "시작"} 단계에서 프로세스가 사라졌습니다. 끝났다는 기록이 없어 강제 종료나 메모리 부족일 수 있습니다.\n마지막 신호 ${day(run.ended_at)}. 같은 명령을 다시 실행하면 끝난 단계는 재사용합니다.`;
  if (run.state === "lost") return `${duration(run.seconds_since_heartbeat)} 동안 신호가 없습니다. 프로세스가 끝났는지는 확인되지 않았습니다.`;
  if (run.stalled) return `${run.current} ${run.done.toLocaleString()}에서 ${duration(run.seconds_since_progress)}째 진행이 없습니다. 프로세스는 살아 있고 서버 연결도 정상입니다.`;
  return "";
}

function showRun(run) {
  at("message").textContent = "";
  at("comparison").hidden = true;
  at("detail").hidden = false;
  document.title = `${ACTIVE.has(run.state) && run.total ? `${percent(run)} ` : ""}${run.experiment}`;
  at("name").textContent = run.experiment;
  const kind = kindOf(run.recipe);
  if (changed("kind", kind)) {
    at("kind").dataset.icon = kind;
    at("kind").replaceChildren(icon(kind));
  }
  at("state").classList.add("state");
  at("state").textContent = STATES[stateOf(run)];
  at("state").dataset.state = stateOf(run);
  const unknown = offline && ACTIVE.has(run.state)
    ? `${clock(received, true)}에 받은 값입니다. 그때 상태는 "${STATES[run.stalled ? "stalled" : run.state]}"이고, 지금 상태는 다시 연결되어야 알 수 있습니다. 학습은 계속되고 있을 수 있습니다.` : "";
  at("unknown").hidden = !unknown;
  if (at("unknown").textContent !== unknown) at("unknown").textContent = unknown;
  at("subtitle").textContent = [run.organization, run.category, run.task_type, run.recipe].filter(Boolean).join(", ");
  showStats(run);
  const alert = unknown ? "" : troubleOf(run);
  at("alert").hidden = !alert;
  at("alert").dataset.state = stateOf(run);
  if (at("alert").textContent !== alert) at("alert").textContent = alert;
  showGraphs(run);
  showProgress(run);
}

// Adds the steps logged since the last call; false when `wanted` says that nobody is interested any more.
async function readInto(reading, wanted) {
  for (let more = true; more;) {
    const answer = await get(`/api/runs/${encodeURIComponent(reading.experiment)}/metrics?offset=${reading.offset}`);
    if (!wanted()) return false;
    if (answer.reset) reading.series.clear();
    for (const { step, ...values } of answer.points) {
      for (const [name, value] of Object.entries(values)) {
        if (value === null) continue;
        if (!reading.series.has(name)) reading.series.set(name, []);
        reading.series.get(name).push([step, value]);
      }
    }
    reading.offset = answer.offset;
    more = answer.more;
  }
  return true;
}

async function readSteps(run) {
  if (steps.experiment !== run.experiment || steps.startedAt !== run.started_at) steps = freshSteps(run.experiment, run.started_at);
  const reading = steps;
  if (!run.has_metrics || await readInto(reading, () => reading === steps)) showSteps();
}

async function showCompared() {
  if (!compared.length) {
    compared = firstComparison();
    if (compared.length) history.replaceState(null, "", comparisonAddress(compared));
  }
  const chosen = compared, wanted = () => chosen === compared, peers = comparable();
  const candidates = listed.filter((run) => peers.includes(run) || chosen.includes(run.experiment));
  at("detail").hidden = true;
  document.title = "Comparing";
  if (!chosen.length) {
    at("comparison").hidden = true;
    at("message").textContent = "비교할 실험이 없습니다. 같은 레시피로 두 번 이상 실행하면 여기에서 비교할 수 있습니다.";
    return;
  }
  const recipe = recipes.get(chosen[0]), missing = chosen.filter((name) => recipes.get(name) !== recipe || recipe === undefined);
  if (missing.length) {
    at("comparison").hidden = true;
    at("message").textContent = `같은 레시피의 실험이 아니거나 기록이 없습니다: ${missing.join(", ")}`;
    return;
  }
  // finished runs do not change: only an active one is asked about again
  const runs = chosen.map((name) => listed.find((run) => run.experiment === name));
  if (!changed("compared", [chosen, byShare, at("run").clientWidth, candidates.map((run) => run.experiment), runs]) && !runs.some((run) => ACTIVE.has(run.state))) return;
  let answer = null, series = [];
  if (chosen.length > 1) {
    for (const run of runs) {
      if (readings.get(run.experiment)?.startedAt !== run.started_at) readings.set(run.experiment, freshSteps(run.experiment, run.started_at));
    }
    const read = runs.map((run) => readings.get(run.experiment));
    const query = new URLSearchParams([["baseline", chosen[0]], ...chosen.slice(1).map((name) => ["experiment", name])]);
    try {
      [answer] = await Promise.all([get(`/api/comparison?${query}`), ...read.map((reading) => readInto(reading, wanted))]);
    } catch (error) {
      drawn.delete("compared");
      readings = new Map();   // a request that is still under way would add its steps a second time
      throw error;
    }
    series = read.map((reading) => reading.series);
  }
  if (!wanted()) return;
  at("message").textContent = "";
  at("comparison").hidden = false;
  showComparison(at("comparison"), { chosen, candidates, answer, series, byShare, onChange: compare, onShare: (value) => { byShare = value; poll(); } });
}

function showSteps() {
  if (!changed("steps", [steps.offset, at("detail").clientWidth])) return;
  if (latest) showStats(latest);
  const names = metricNames(), charts = at("charts");
  charts.style.minHeight = `${charts.offsetHeight}px`;   // or the page would jump up while they are drawn
  // the grid decides how wide a card is, so an empty one is measured first
  charts.replaceChildren(...names.map(() => make("section", "", { class: "chart" })));
  const widths = [...charts.children].map((card) => card.clientWidth - 2 * parseFloat(getComputedStyle(card).paddingLeft));
  charts.replaceChildren(...names.map((name, i) => chartCard(name, steps.series.get(name), widths[i])));
  charts.style.minHeight = "";
}

// A line is JSON (LOG_FORMAT=json), the console form `time [level] event [logger] key=value`, or another library's own text.
const CONSOLE = /^(\d{4}-\d\d-\d\dT\S+) \[(\w+)\s*\] (.*?)(?:\s+\[[\w.]+\]\s*(.*))?$/;

function parsed(line) {
  let record = null;
  try { record = JSON.parse(line); } catch { /* not JSON */ }
  if (record !== null && typeof record === "object") {
    const { timestamp, level = "", event = "", logger, ...values } = record;
    return { timestamp, level, event, values: Object.entries(values).map(([key, value]) => `${key}=${typeof value === "string" ? value : JSON.stringify(value)}`).join("  ") };
  }
  const [, timestamp, level, event, values = ""] = CONSOLE.exec(line) ?? [];
  return timestamp ? { timestamp, level, event: event.trim(), values } : null;
}

function logLine(line) {
  const row = document.createElement("p"), record = parsed(line);
  if (record === null) {
    row.textContent = line;
    return row;
  }
  const { timestamp, level, event, values } = record;
  if (timestamp) row.append(make("time", clock(new Date(timestamp), true), { title: timestamp }), "  ");
  row.append(make("span", level.padEnd(8), { class: "level", "data-level": level }), make("span", event, { class: "event" }), "  ",
             make("span", values.replace(`experiment=${selected}`, "").trim(), { class: "values" }));
  return row;
}

function showLog({ lines, hidden }) {
  if (!changed("log", [lines, hidden, requests])) return;
  at("http").hidden = !hidden && !requests;
  at("http").textContent = requests ? "HTTP 요청 숨기기" : `HTTP 요청 ${hidden.toLocaleString()}줄 보기`;
  at("http").setAttribute("aria-pressed", requests);
  const log = at("log"), following = log.scrollHeight - log.scrollTop - log.clientHeight < 8;
  log.replaceChildren(...lines.length ? lines.map(logLine) : [make("p", "아직 로그가 없습니다")]);
  if (following) log.scrollTop = log.scrollHeight;
}

async function showSelected() {
  const experiment = selected, path = `/api/runs/${encodeURIComponent(experiment)}`;
  try {
    const [run, log] = await Promise.all([get(path), get(`${path}/log?http=${requests}`)]);
    if (experiment !== selected) return;
    latest = run;
    showRun(run);
    showLog(log);
    await readSteps(run);
  } catch (error) {
    if (!(error instanceof Missing)) throw error;
    if (experiment !== selected) return;
    at("detail").hidden = at("comparison").hidden = true;
    at("message").textContent = `이 실험의 기록이 없습니다: ${experiment}`;
  }
}

// Whether what is on the page is current, which is another question than how the run is doing.
function showConnection() {
  if (received === null && !offline) return;
  const since = received === null ? null : Date.now() - received;
  const state = offline ? "offline" : since > LATE ? "late" : "live";
  at("connection").dataset.state = state;
  at("connection").textContent = state === "offline" ? `${offline}, 다시 시도 중${received ? `, 마지막 수신 ${clock(received, true)}` : ""}`
    : `${state === "late" ? "응답 지연" : "연결 정상"}, ${duration(since / 1000)} 전 수신`;
}

function connected() {
  received = new Date();
  document.querySelector("main").className = "";
  at("token").hidden = true;
  showConnection();
}

function disconnected(error) {
  if (error instanceof NeedsToken) {
    if (at("token").hidden) {
      at("token").hidden = false;
      at("token-value").focus();
    }
    return;
  }
  offline = error.message.startsWith("서버 오류") ? error.message : "서버와 연결 끊김";
  document.querySelector("main").className = "stale";
  showConnection();
  if (received === null) return;
  showRuns(listed);
  if (latest) showRun(latest);
}

async function poll() {
  if (polling) { again = true; return; }
  polling = true;
  try {
    const runs = await get("/api/runs?limit=200");
    if (!selected && !compared && runs.length) {
      selected = runs[0].experiment;   // active runs come first, then the latest
      history.replaceState(null, "", `?run=${encodeURIComponent(selected)}`);
    }
    recipes = new Map(runs.map((run) => [run.experiment, run.recipe]));
    listed = runs;
    offline = null;
    received = new Date();
    showRuns(runs);
    if (compared) await showCompared();
    else if (selected) await showSelected();
    else at("message").textContent = "아직 기록된 실행이 없습니다. 이 서버에서 llmclick run <config> 를 실행하면 여기에 나옵니다.";
    connected();
  } catch (error) {
    disconnected(error);
  } finally {
    polling = false;
  }
  if (again) { again = false; poll(); }
}

function gauge(name, title, text, share, high) {
  const box = document.createElement("div"), head = document.createElement("div");
  box.className = "gauge";
  head.append(icon(name), make("span", title), make("b", text));
  box.append(head);
  if (share !== null) box.append(make("progress", "", { value: share, "aria-hidden": "true", class: share >= high ? "high" : "" }));
  return box;
}

async function readGpus() {
  let gpus;
  try { gpus = await get("/api/system/gpus"); } catch { return; }   // `poll` reports a lost connection
  at("gpu-section").hidden = gpus.length === 0;
  at("gpus").className = gpus.length > 1 ? "many" : "";
  at("gpus").replaceChildren(...gpus.map((gpu) => {
    const card = document.createElement("div"), gauges = document.createElement("div");
    const { utilization, memory_used_mib: used, memory_total_mib: total, temperature, power_watts: watts, power_limit_watts: limit } = gpu;
    gauges.className = "gauges";
    // a busy GPU is what training wants, so only memory, heat and power turn to the warning colour
    if (utilization !== null) gauges.append(gauge("utilization", "사용률", `${utilization}%`, utilization / 100, Infinity));
    if (temperature !== null) gauges.append(gauge("temperature", "온도", `${temperature}°C`, temperature / 100, 0.8));
    if (used !== null && total) gauges.append(gauge("memory", "메모리", `${(used / 1024).toFixed(1)} / ${(total / 1024).toFixed(0)} GiB`, used / total, 0.9));
    if (watts !== null) gauges.append(gauge("power", "전력", limit ? `${Math.round(watts)} / ${Math.round(limit)} W` : `${Math.round(watts)} W`, limit ? watts / limit : null, 0.95));
    card.append(make("small", `GPU ${gpu.index}  ${gpu.name}`), gauges);
    return card;
  }));
}

function repeat(work, every) {
  setInterval(() => { if (!document.hidden) work(); }, every);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) work(); });
  work();
}

addEventListener("popstate", () => { leave(); readAddress(); reset(); poll(); });
addEventListener("resize", () => { if (compared) poll(); else if (latest) showSteps(); });
at("fold").append(icon("panel"));
at("fold").addEventListener("click", () => {
  const folded = !at("runs").hidden;
  localStorage.setItem("folded", folded);
  fold(folded);
  dispatchEvent(new Event("resize"));   // the charts have another width now
});
fold(localStorage.getItem("folded") === "true");
at("tab-monitor").addEventListener("click", openMonitor);
at("tab-compare").addEventListener("click", () => { if (!compared) compare(previous.compared ?? []); });
readAddress();
reset();
at("token").addEventListener("submit", (event) => {
  event.preventDefault();
  sessionStorage.setItem("token", at("token-value").value);
  at("token-value").value = "";
  poll();
  readGpus();
});
for (const slot of document.querySelectorAll(".tile[data-icon]")) slot.append(icon(slot.dataset.icon));
at("http").addEventListener("click", () => { requests = !requests; poll(); });
setInterval(showConnection, 1000);
repeat(poll, RUNS_EVERY);
repeat(readGpus, GPUS_EVERY);
