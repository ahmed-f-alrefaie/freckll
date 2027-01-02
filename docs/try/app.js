const $ = (id) => document.getElementById(`try-${id}`);
const form = $("settings");
const slider = $("step");
const svg = $("plot");
const tooltip = $("tooltip");

const SUBSCRIPT = (name) => name.replace(/\d/g, (digit) => "₀₁₂₃₄₅₆₇₈₉"[digit]);
const SUPERSCRIPT = (number) =>
  String(number).replace(/[-\d]/g, (c) => (c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]));
// Equilibrium temperature of each planet in K
const TEMPERATURES = {
  gj1214b: 567,
  gj436b: 686,
  wasp39b: 1166,
  hd189733b: 1209,
  hd209458b: 1459,
};

let worker = null;
let atmosphere = null;
let steps = [];
let following = true;
let drawing = false;
const hidden = new Set();

const scientific = (value) => {
  if (value < 1e-30) return "0";
  const [digits, exponent] = value.toExponential(1).split("e");
  return `${digits} × 10${SUPERSCRIPT(Number(exponent))}`;
};

function duration(seconds) {
  const units = [
    ["years", 31557600],
    ["days", 86400],
    ["hours", 3600],
    ["minutes", 60],
    ["seconds", 1],
  ];
  const [name, size] =
    units.find(([, size]) => seconds >= size) ?? units.at(-1);
  const value = seconds / size;
  if (value === 0) return "0 seconds";
  return `${
    value >= 1e5 || value < 0.1
      ? scientific(value)
      : Number(value.toPrecision(2))
  } ${name}`;
}

// Settings

const SHOW = {
  temperature: (value) => `${value} K`,
  kzz: (value) => `10${SUPERSCRIPT(value)} cm²/s`,
  metallicity: (value) => `${Number((10 ** value).toPrecision(2))} × solar`,
  co_ratio: (value) => value,
};

function showSettings() {
  for (const [name, show] of Object.entries(SHOW)) {
    const input = form.elements[name];
    $(`${name}-value`).textContent = show(input.value);
    input.setAttribute("aria-valuetext", show(input.value));
  }
}

form.addEventListener("input", (event) => {
  if (event.target.name === "planet")
    form.elements.temperature.value = TEMPERATURES[event.target.value];
  showSettings();
});

// Running

function setRunning(running) {
  $("run").disabled = running;
  $("stop").disabled = !running;
  $("plot-card").setAttribute("aria-busy", running);
}

const setStatus = (text) => ($("status").textContent = text);

function startWorker() {
  worker = new Worker(new URL("worker.js", import.meta.url), {
    type: "module",
  });
  worker.onmessage = ({ data }) => receive(data);
  worker.onerror = () => {
    stopWorker();
    setStatus(
      "Python could not be loaded. Check your connection and try again.",
    );
  };
}

function stopWorker() {
  worker?.terminate();
  worker = null;
  setRunning(false);
}

function receive(message) {
  if (message.type === "status") {
    setStatus(message.text);
  } else if (message.type === "start") {
    atmosphere = message;
    steps = [];
    following = true;
  } else if (message.type === "step") {
    steps.push(message);
    slider.max = steps.length - 1;
    slider.disabled = false;
    if (following) slider.value = slider.max;
    setStatus(`Running: step ${steps.length - 1}`);
    requestDraw();
  } else if (message.type === "end") {
    setRunning(false);
    const time = duration(steps.at(-1).time);
    if (!message.success) setStatus(`The solver got stuck after ${time}.`);
    else if (message.steady)
      setStatus(`Steady state after ${time}. Drag the slider to go back.`);
    else
      setStatus(
        `Still changing slowly after ${time}, as reactions are slow when it is this cool or mixing is weak. Drag the slider to go back.`,
      );
  } else {
    stopWorker();
    console.error(message.text);
    setStatus("Something went wrong. Try other settings or reload the page.");
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!worker) startWorker();
  setRunning(true);
  setStatus("Loading…");
  const values = form.elements;
  worker.postMessage({
    planet: values.planet.value,
    temperature: Number(values.temperature.value),
    kzz: 10 ** values.kzz.value,
    metallicity: 10 ** values.metallicity.value,
    co_ratio: Number(values.co_ratio.value),
    starlight: values.starlight.checked,
  });
});

$("stop").addEventListener("click", () => {
  // Python cannot be interrupted, so the next run loads it again from the cache
  stopWorker();
  setStatus("Stopped.");
});

slider.addEventListener("input", () => {
  following = slider.value === slider.max;
  requestDraw();
});

// Plot

const WIDTH = 640;
const HEIGHT = 400;
const MARGIN = { left: 58, right: 14, top: 12, bottom: 46 };
const MIN_VMR = -12;
const x = (vmr) =>
  MARGIN.left +
  (1 - Math.max(Math.log10(vmr), MIN_VMR - 1) / MIN_VMR) *
    (WIDTH - MARGIN.left - MARGIN.right);
// From 10^-6 bar at the top to 100 bar at the bottom
const y = (pressure) =>
  MARGIN.top +
  ((Math.log10(pressure) + 6) / 8) * (HEIGHT - MARGIN.top - MARGIN.bottom);

function element(name, attributes, parent, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes))
    node.setAttribute(key, value);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function drawAxes() {
  const bottom = HEIGHT - MARGIN.bottom;
  const clip = element("clipPath", { id: "try-clip" }, svg);
  const inside = {
    x: MARGIN.left,
    y: MARGIN.top,
    width: WIDTH - MARGIN.left - MARGIN.right,
    height: bottom - MARGIN.top,
  };
  element("rect", inside, clip);
  for (let power = MIN_VMR; power <= 0; power += 2) {
    const at = x(10 ** power);
    element(
      "line",
      { x1: at, x2: at, y1: MARGIN.top, y2: bottom, class: "grid" },
      svg,
    );
    const label = power ? `10${SUPERSCRIPT(power)}` : "1";
    element(
      "text",
      { x: at, y: bottom + 18, "text-anchor": "middle" },
      svg,
      label,
    );
  }
  for (let power = -6; power <= 2; power += 2) {
    const at = y(10 ** power);
    element(
      "line",
      {
        x1: MARGIN.left,
        x2: WIDTH - MARGIN.right,
        y1: at,
        y2: at,
        class: "grid",
      },
      svg,
    );
    const label = power ? `10${SUPERSCRIPT(power)}` : "1";
    element(
      "text",
      { x: MARGIN.left - 8, y: at + 4, "text-anchor": "end" },
      svg,
      label,
    );
  }
  const middle = (MARGIN.left + WIDTH - MARGIN.right) / 2;
  element(
    "text",
    { x: middle, y: HEIGHT - 6, "text-anchor": "middle" },
    svg,
    "Abundance (volume mixing ratio)",
  );
  element(
    "text",
    {
      transform: `translate(14 ${bottom / 2}) rotate(-90)`,
      "text-anchor": "middle",
    },
    svg,
    "Pressure (bar)",
  );
}

const SPECIES = ["H2O", "CH4", "CO", "NH3", "CO2", "HCN", "N2", "H"];
drawAxes();
const lines = element("g", { "clip-path": "url(#try-clip)" }, svg);
const paths = SPECIES.map((_, i) =>
  element("path", { class: `series series-${i + 1}` }, lines),
);
const crosshair = element(
  "line",
  {
    x1: MARGIN.left,
    x2: WIDTH - MARGIN.right,
    class: "crosshair",
    visibility: "hidden",
  },
  svg,
);

SPECIES.forEach((name, i) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `series-${i + 1}`;
  button.textContent = SUBSCRIPT(name);
  button.setAttribute("aria-pressed", "true");
  button.addEventListener("click", () => {
    if (!hidden.delete(i)) hidden.add(i);
    button.setAttribute("aria-pressed", !hidden.has(i));
    requestDraw();
  });
  $("legend").append(button);
});

function requestDraw() {
  if (drawing) return;
  drawing = true;
  requestAnimationFrame(() => {
    drawing = false;
    draw();
  });
}

function draw() {
  const step = steps[slider.value];
  if (!step) return;
  const { pressure } = atmosphere;
  paths.forEach((path, i) => {
    const points = step.vmr[i].map(
      (vmr, j) => `${x(vmr).toFixed(1)} ${y(pressure[j]).toFixed(1)}`,
    );
    path.setAttribute("d", `M${points.join("L")}`);
    path.setAttribute("visibility", hidden.has(i) ? "hidden" : "visible");
  });
  const time = duration(step.time);
  $("time").textContent = time;
  slider.setAttribute("aria-valuetext", time);
  if ($("table").open) drawTable(step);
  if (layer !== null) showTooltip();
}

function drawTable(step) {
  const rows = [["Pressure (bar)", ...SPECIES.map(SUBSCRIPT)]];
  atmosphere.pressure.forEach((pressure, j) => {
    if (j % 5 === 0)
      rows.push([
        scientific(pressure),
        ...step.vmr.map((vmr) => scientific(vmr[j])),
      ]);
  });
  $("table-body").replaceChildren(
    ...rows.map((row, i) => {
      const tr = document.createElement("tr");
      row.forEach((text, j) => {
        const cell = document.createElement(i && j ? "td" : "th");
        cell.scope = i ? "row" : "col";
        cell.textContent = text;
        tr.append(cell);
      });
      return tr;
    }),
  );
}
$("table").addEventListener("toggle", requestDraw);

// Values at the pressure under the pointer, or chosen with the arrow keys

let layer = null;

function showTooltip() {
  const step = steps[slider.value];
  if (!step || layer === null) return;
  const at = y(atmosphere.pressure[layer]);
  crosshair.setAttribute("y1", at);
  crosshair.setAttribute("y2", at);
  crosshair.setAttribute("visibility", "visible");

  const title = document.createElement("div");
  title.textContent = `${scientific(
    atmosphere.pressure[layer],
  )} bar, ${Math.round(atmosphere.temperature[layer])} K`;
  const rows = SPECIES.map((name, i) => [name, step.vmr[i][layer], i])
    .filter(([, , i]) => !hidden.has(i))
    .sort((a, b) => b[1] - a[1])
    .map(([name, vmr, i]) => {
      const row = document.createElement("div");
      row.className = `series-${i + 1}`;
      const value = document.createElement("strong");
      value.textContent = scientific(vmr);
      row.append(value, ` ${SUBSCRIPT(name)}`);
      return row;
    });
  tooltip.replaceChildren(title, ...rows);
  tooltip.hidden = false;
  const room = svg.clientHeight - tooltip.offsetHeight;
  tooltip.style.top = `${Math.max(
    0,
    Math.min(room, (at / HEIGHT) * svg.clientHeight + 12),
  )}px`;
}

function hideTooltip() {
  layer = null;
  tooltip.hidden = true;
  crosshair.setAttribute("visibility", "hidden");
}

svg.addEventListener("pointermove", (event) => {
  if (!atmosphere) return;
  const box = svg.getBoundingClientRect();
  const at = ((event.clientY - box.top) / box.height) * HEIGHT;
  const distance = atmosphere.pressure.map((pressure) =>
    Math.abs(y(pressure) - at),
  );
  layer = distance.indexOf(Math.min(...distance));
  // Keep the values away from the pointer
  tooltip.classList.toggle("left", event.clientX - box.left > box.width / 2);
  showTooltip();
});
svg.addEventListener("pointerleave", hideTooltip);
svg.addEventListener("blur", hideTooltip);
svg.addEventListener("keydown", (event) => {
  const move = { ArrowUp: 1, ArrowDown: -1 }[event.key];
  if (!move || !atmosphere) return;
  event.preventDefault();
  const last = atmosphere.pressure.length - 1;
  layer = Math.max(0, Math.min(last, (layer ?? Math.floor(last / 2)) + move));
  showTooltip();
});

showSettings();
setRunning(false);
