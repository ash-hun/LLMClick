// The page's icons: line drawings on a 24 by 24 grid, decorative, always beside a text that says the same.

const PATHS = {
  train: "M4 4v16h16M7 8c3 0 3 7 6 7s3-4 6-4",
  data: "M5 6c0-3.5 14-3.5 14 0v12c0 3.5-14 3.5-14 0zM5 6c0 3.5 14 3.5 14 0M5 12c0 3.5 14 3.5 14 0",
  evaluation: "M4 12.5l5 5L20 6.500",
  export: "M12 15V4M8 8l4-4 4 4M5 14v5h14v-5",
  finished: "M6 12.500l4 4L18 8",
  active: "M9 6l9 6-9 6z",
  error: "M12 5v9M12 18.500v.5",
  other: "M7 12h10",
  panel: "M4 5h16v14H4zM10 5v14",
  chevron: "M9 6l6 6-6 6",
  file: "M6 3h8l4 4v14H6zM14 3v4h4",
  stage: "M12 4l8 4-8 4-8-4zM4 12l8 4 8-4M4 16l8 4 8-4",
  graph: "M4 4h5v5H4zM4 15h5v5H4zM15 9.500h5v5h-5zM9 6.500h3v11H9M12 12h3",
  log: "M4 5h16v14H4zM7.500 9.500l3 2.500-3 2.500M13 15h4",
  utilization: "M4.500 17a8.500 8.500 0 1 1 15 0M12 14l4-5",
  memory: "M4 8h16v8H4zM8 8V5M12 8V5M16 8V5M8 19v-3M12 19v-3M16 19v-3",
  temperature: "M10 14V5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0zM12 10v7",
  power: "M13 3L6 13h5l-1 8 8-11h-6z",
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("icon");
  path.setAttribute("d", PATHS[name]);
  svg.append(path);
  return svg;
}

// Which channel a recipe belongs to, by the names the registry uses.
export function kindOf(recipe) {
  if (recipe.startsWith("data_")) return "data";
  if (recipe.startsWith("evaluation_")) return "evaluation";
  return recipe.endsWith("_export") ? "export" : "train";
}

export function tile(name) {
  const made = document.createElement("span");
  made.className = "tile";
  made.dataset.icon = name;
  made.append(icon(name));
  return made;
}
