// Experiments of one recipe beside a baseline: final scores, the settings that differ, and their curves in one plot.

import { formatNumber, overlayCard } from "./metric_chart.js";
import { day, make } from "./page_text.js";
import { tile } from "./icon_set.js";

export const OTHERS = 3;
// The baseline is drawn in the text colour, the others in the three hues that stay apart for every reader.
const HUES = ["ink", "blue", "orange", "aqua"];
const SHOWN = 60;   // characters of a setting; the whole value is in its title

function plain(value) {
  return value === null ? "없음" : typeof value === "string" ? value : JSON.stringify(value);
}

function section(kind, title, note, ...content) {
  const made = document.createElement("section"), head = make("div", "", { class: "title" });
  head.append(tile(kind), make("h3", title), make("small", note));
  made.append(head, ...content);
  return made;
}

function table(runs, first, rows) {
  const box = make("div", "", { class: "table", tabindex: "0" }), made = document.createElement("table"), top = document.createElement("tr");
  top.append(make("th", first, { scope: "col" }), ...runs.map((run, i) => {
    const cell = make("th", "", { scope: "col" });
    cell.append(make("span", run.experiment, { class: "swatch", "data-hue": HUES[i] }), make("small", i ? "" : "기준"));
    return cell;
  }));
  const head = document.createElement("thead"), body = document.createElement("tbody");
  head.append(top);
  body.append(...rows.map(([name, cells]) => {
    const row = document.createElement("tr");
    row.append(make("th", name, { scope: "row" }), ...cells);
    return row;
  }));
  made.append(head, body);
  box.append(made);
  return box;
}

function scoreCell(score) {
  if (score === null) return make("td", "없음", { class: "none" });
  const cell = make("td", "");
  cell.append(make("b", formatNumber(score.value)));
  if (score.stderr !== null) cell.append(make("small", ` ± ${formatNumber(score.stderr)}`));
  if (score.delta !== null) {
    const sign = score.delta > 0 ? "+" : "", said = score.decided === null ? "" : score.decided ? ", 유의한 차이" : ", 동률";
    cell.append(make("small", `${sign}${formatNumber(score.delta)}${said}`, { class: "delta", "data-decided": score.decided,
      title: score.margin === null ? "표준오차가 없어 판정하지 않음" : `95% 구간 ±${formatNumber(score.margin)}` }));
  }
  return cell;
}

function picker(chosen, candidates, onChange) {
  const [baseline, ...others] = chosen, box = make("div", "", { class: "picker" });
  const label = make("label", "기준 "), select = document.createElement("select");
  for (const [recipe, runs] of Map.groupBy(candidates, (run) => run.recipe)) {
    const group = make("optgroup", "", { label: recipe });
    group.append(...runs.map((run) => make("option", run.experiment, { value: run.experiment })));
    select.append(group);
  }
  const { recipe } = candidates.find((run) => run.experiment === baseline);
  select.value = baseline;
  select.addEventListener("change", () => {
    const now = candidates.find((run) => run.experiment === select.value);   // the others stay only when they still fit
    onChange([select.value, ...now.recipe === recipe ? others.filter((name) => name !== select.value) : []]);
  });
  label.append(select);
  const list = make("div", "", { class: "choices", role: "group", "aria-label": `비교할 실험, ${OTHERS}개까지` });
  for (const run of candidates.filter((each) => each.recipe === recipe && each.experiment !== baseline)) {
    const on = others.includes(run.experiment);
    const button = make("button", run.experiment, { class: "chip", "aria-pressed": on, title: run.ended_at ? `끝 ${day(run.ended_at)}` : "" });
    button.disabled = !on && others.length >= OTHERS;
    button.addEventListener("click", () => onChange(on ? chosen.filter((name) => name !== run.experiment) : [...chosen, run.experiment]));
    list.append(button);
  }
  box.append(label, list);
  return box;
}

function curves(runs, series, byShare, onShare) {
  const names = [...new Set(series.flatMap((each) => [...each.keys()]))].filter((name) => series.filter((each) => each.has(name)).length > 1);
  if (!names.length) return [];
  const choice = make("div", "", { class: "choices", role: "group", "aria-label": "가로축" });
  for (const [text, value] of [["스텝", false], ["진행률", true]]) {
    const button = make("button", text, { class: "chip", "aria-pressed": value === byShare });
    button.addEventListener("click", () => onShare(value));
    choice.append(button);
  }
  const charts = make("div", "", { class: "charts" });
  charts.append(...names.map(() => make("section", "", { class: "chart" })));
  const draw = () => {   // the grid decides how wide a card is, so an empty one is measured first
    const widths = [...charts.children].map((card) => card.clientWidth - 2 * parseFloat(getComputedStyle(card).paddingLeft));
    charts.replaceChildren(...names.map((name, i) => overlayCard(name, runs.flatMap((run, at) => {
      const points = series[at].get(name);
      if (!points) return [];
      const last = Math.max(...[...series[at].values()].map((each) => each.at(-1)[0]));
      const total = run.state === "running" && run.total > last ? run.total : last;   // the share of an unfinished training is of all its steps
      return [{ label: run.experiment, hue: HUES[at], points, total }];
    }), widths[i], byShare)));
    charts.style.minHeight = "";
  };
  const keys = make("p", "", { class: "keys" });
  keys.append(...runs.map((run, i) => make("span", run.experiment, { class: "swatch", "data-hue": HUES[i] })));
  return [section("train", "학습 곡선", "", choice, keys), charts, draw];
}

// `chosen` starts with the baseline. `series` holds each run's metrics by name, in the order of `answer.runs`.
// Only the parts whose content changed are replaced, so an open list or a scrolled table survives the polling of an active run.
export function showComparison(container, { chosen, candidates, answer, series, byShare, onChange, onShare }) {
  const focused = container.contains(document.activeElement) ? document.activeElement.textContent : null;
  const hero = document.createElement("section"), head = make("div", "", { class: "title" }), words = document.createElement("div");
  words.append(make("h2", "Comparing"), make("small", `기준 하나와, 같은 레시피로 만든 실험 ${OTHERS}개까지`));
  head.append(tile("graph"), words);
  hero.append(head, picker(chosen, candidates, onChange));
  const parts = [hero];
  let draw = null;
  if (answer === null) {
    const recipes = candidates.filter((run) => run.experiment === chosen[0]).map((run) => run.recipe);
    hero.append(make("p", candidates.some((run) => run.recipe === recipes[0] && run.experiment !== chosen[0]) ? "비교할 실험을 고르세요." : "같은 레시피로 만든 다른 실험이 없습니다. 기준을 바꾸세요."));
  } else {
    const { runs, metrics, settings } = answer;
    const otherData = runs.filter((_, i) => answer.same_data[i] === false).map((run) => run.experiment);
    if (otherData.length) hero.append(make("p", `데이터 단계(원본, 나누기, 전처리)가 기준과 다릅니다: ${otherData.join(", ")}. 지표 차이에 데이터의 차이가 섞여 있습니다.`, { class: "banner", "data-state": "stalled" }));
    const judged = metrics.some((row) => row.scores.some((score) => score && score.decided !== null));
    parts.push(section("evaluation", "최종 지표", judged ? "차이는 기준 대비. 95% 구간을 넘으면 유의한 차이, 아니면 동률" : "차이는 기준 대비. 표준오차가 없어 유의한지는 판정하지 않음",
      metrics.length ? table(runs, "지표", metrics.map((row) => [row.name, row.scores.map(scoreCell)])) : make("p", "이 실험들에는 비교할 최종 지표가 없습니다.")));
    parts.push(section("file", "다른 설정", `같은 설정 ${answer.same_settings}개는 숨김`,
      settings.length ? table(runs, "설정", settings.map((row) => [row.key, row.values.map((value, i) => {
        const text = plain(value), same = i > 0 && text === plain(row.values[0]);
        return make("td", text.length > SHOWN ? `${text.slice(0, SHOWN)}…` : text, { title: text, class: same ? "none" : "" });
      })])) : make("p", "설정이 모두 같습니다.")));
    const [choice, charts, later] = curves(runs, series, byShare, onShare);
    if (choice) {
      parts.push(choice, charts);
      draw = later;
    }
  }
  const stale = [...container.children];
  parts.forEach((part, i) => {
    if (stale[i] && !part.classList.contains("charts") && part.isEqualNode(stale[i])) return;
    if (stale[i]) part.style.minHeight = part.classList.contains("charts") ? `${stale[i].offsetHeight}px` : "";   // or the page would jump up while they are drawn
    if (stale[i]) stale[i].replaceWith(part); else container.append(part);
  });
  stale.slice(parts.length).forEach((part) => part.remove());
  draw?.();
  if (focused) [...container.querySelectorAll("button")].find((button) => button.textContent === focused)?.focus();
}
