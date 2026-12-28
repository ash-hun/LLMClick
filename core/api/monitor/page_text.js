// Elements and times as every part of the page writes them. Text goes in through textContent only.

const two = (number) => String(number).padStart(2, "0");

export function make(tag, text, attributes = {}) {
  const made = document.createElement(tag);
  made.textContent = text;
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
}

// A mark whose explanation shows while it is pointed at or focused.
export function hint(text) {
  const mark = make("span", "i", { class: "hint", tabindex: "0", role: "note", "aria-label": text });
  mark.append(make("span", text, { "aria-hidden": "true" }));
  return mark;
}

export function duration(seconds) {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))}초`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}분 ${Math.round(seconds % 60)}초`;
  return `${Math.floor(seconds / 3600)}시간 ${Math.floor(seconds % 3600 / 60)}분`;
}

export function clock(date, seconds = false) {
  return [date.getHours(), date.getMinutes(), ...seconds ? [date.getSeconds()] : []].map(two).join(":");
}

export function dateTime(text) {
  const date = new Date(text);
  return `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())} ${clock(date)}`;
}

export function day(text) {
  const date = new Date(text);
  return `${two(date.getMonth() + 1)}-${two(date.getDate())} ${clock(date)}`;
}
