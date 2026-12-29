import { assets, check, hash } from "./assets.js";
import { problem } from "./runtime.js";
import { Session } from "./session.js";

const $ = id => document.getElementById(id);
const BUDGET = 50;
const BLOCK = 5;
const TEE = [
  [
    [-60, 0],
    [60, 0],
    [60, 30],
    [-60, 30],
  ],
  [
    [-15, 30],
    [15, 30],
    [15, 120],
    [-15, 120],
  ],
];
const say = text => {
  $("status").textContent = text;
};
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const pause = ms => (motion.matches ? Promise.resolve() : new Promise(resolve => setTimeout(resolve, ms)));
let session,
  tasks,
  index = 0,
  mode = "loading",
  custom = false,
  grab = null;
let state,
  goal,
  path = [],
  steps = 0,
  imagined = [],
  actual = [];

const world = $("world").getContext("2d");

function tee([x, y, angle], paint) {
  world.save();
  world.translate(x, y);
  world.rotate(angle);
  for (const polygon of TEE) {
    world.beginPath();
    for (const [px, py] of polygon) world.lineTo(px, py);
    world.closePath();
    paint();
  }
  world.restore();
}

function draw() {
  world.setTransform(2, 0, 0, 2, 0, 0);
  world.fillStyle = "#fff";
  world.fillRect(0, 0, 512, 512);
  world.strokeStyle = "#d3d3d3";
  world.lineWidth = 4;
  world.strokeRect(5, 5, 501, 501);
  if (!state) return;
  tee(state.slice(2, 5), () => {
    world.fillStyle = "#8fa3b8";
    world.fill();
  });
  world.setLineDash([6, 4]);
  world.lineWidth = 2;
  world.strokeStyle = "#008a17";
  tee(goal.slice(2, 5), () => world.stroke());
  world.beginPath();
  world.arc(goal[0], goal[1], 15, 0, 7);
  world.stroke();
  if (path.length) {
    world.setLineDash([2, 5]);
    world.strokeStyle = "#4169e1";
    world.beginPath();
    world.moveTo(state[0], state[1]);
    for (const s of path) world.lineTo(s[0], s[1]);
    world.stroke();
  }
  world.setLineDash([]);
  world.fillStyle = "#4169e1";
  world.beginPath();
  world.arc(state[0], state[1], 15, 0, 7);
  world.fill();
}

function showImage(id, rgb) {
  const image = new ImageData(64, 64);
  for (let i = 0, p = 0; i < rgb.length; i += 3, p += 4) {
    image.data.set([rgb[i], rgb[i + 1], rgb[i + 2], 255], p);
  }
  $(id).getContext("2d").putImageData(image, 0, 0);
  $(id).parentNode.classList.remove("empty");
}

// Both the plot and the table use the same time axis and initial distance.
const chart = $("chart");
const xAt = step => 67 + (step / BUDGET) * (chart.viewBox.baseVal.width - 85);
const rawUnits = () => actual[0]?.[1] === 0;
const scaled = d => (rawUnits() ? d : (d * 100) / (actual[0]?.[1] || 1));
const label = v => (rawUnits() ? `${Math.round(v)} u` : `${Math.round(v)}%`);
const display = hit => (hit ? label(scaled(hit[1])) : "—");

function rows() {
  const ticks = new Set([...imagined.flat(), ...actual].map(([step]) => step));
  return [...ticks]
    .sort((a, b) => a - b)
    .map(step => [
      String(step),
      ...[imagined[0], imagined[1], actual].map(set => display(set?.find(p => p[0] === step))),
    ]);
}

function drawChart() {
  // Keep the axis labels in CSS pixels even when the panels stack on a phone.
  const width = chart.clientWidth;
  if (!width) return;
  chart.viewBox.baseVal.width = width;
  chart.replaceChildren();
  $("tip").hidden = true;
  $("units").textContent = rawUnits()
    ? "Raw latent units (u). Initial distance is zero."
    : "Percent of the initial distance. Lower is closer.";
  const top = Math.max(rawUnits() ? 1 : 100, ...[...imagined.flat(), ...actual].map(p => scaled(p[1])));
  const yAt = v => 184 - (164 * v) / top;
  const svg = (tag, attrs, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    chart.append(node);
  };
  const ticks = width < 360 ? [0, 10, 25, 40, 50] : [0, 10, 20, 25, 30, 40, 50];
  for (const step of ticks) {
    svg("text", { x: xAt(step), y: 208, "text-anchor": "middle" }, step);
  }
  for (const value of [0, top / 2, top]) {
    const y = yAt(value);
    svg("line", { class: "grid", x1: xAt(0), x2: xAt(50), y1: y, y2: y });
    svg("text", { x: 57, y: y + 4, "text-anchor": "end" }, label(value));
  }
  if (!actual.length) {
    svg(
      "text",
      { x: xAt(25), y: 81, "text-anchor": "middle" },
      width < 320 ? "Run a task to compare" : "Run a task to compare trajectories"
    );
  }
  for (const [i, points] of [...imagined, actual].entries()) {
    if (!points.length) continue;
    const name = points === actual ? "actual" : "imagined";
    const coordinates = points.map(([s, d]) => [xAt(s), yAt(scaled(d))]);
    svg("path", {
      class: name,
      d: `M${coordinates.map(p => p.join(",")).join(" L")}`,
      "data-series": name === "actual" ? "actual" : i + 1,
    });
    for (const [x, y] of coordinates) svg("circle", { class: `dot ${name}`, cx: x, cy: y, r: 3.8 });
  }
  const tbody = $("table").tBodies[0];
  tbody.replaceChildren();
  for (const row of rows()) {
    const tr = tbody.insertRow();
    for (const value of row) tr.insertCell().textContent = value;
  }
}

new ResizeObserver(() => {
  if (chart.clientWidth !== chart.viewBox.baseVal.width) drawChart();
}).observe(chart);

chart.addEventListener("pointermove", event => {
  const box = chart.getBoundingClientRect();
  const x = event.clientX - box.left;
  const near = rows().sort((a, b) => Math.abs(xAt(a[0]) - x) - Math.abs(xAt(b[0]) - x))[0];
  if (!near) return;
  const [step, first, second, observed] = near;
  $("tip").hidden = false;
  $("tip").textContent = `Step ${step} · Plan 1 ${first} · Plan 2 ${second} · Actual ${observed}`;
  $("tip").style.left = `${Math.max(0, Math.min(x, box.width - $("tip").offsetWidth))}px`;
});
chart.addEventListener("pointerleave", () => {
  $("tip").hidden = true;
});

function controls(next) {
  mode = next;
  const working = next === "running",
    batch = next === "benchmark";
  const enabled = !["loading", "error"].includes(next);
  for (const id of ["next", "bench", "run"]) $(id).disabled = !enabled;
  $("world").tabIndex = enabled ? 0 : -1;
  $("run").textContent = working ? "Stop" : next === "done" ? "Run again" : "Run";
  $("bench").textContent = batch ? "Cancel benchmark" : "Benchmark";
  $("retry").hidden = next !== "error";
}

function clear() {
  steps = 0;
  path = [];
  imagined = [];
  actual = [];
  $("hash").textContent = $("ms").textContent = "—";
  $("steps").textContent = "0 / 50";
  for (const id of ["obs", "goal"]) {
    $(id).getContext("2d").clearRect(0, 0, 64, 64);
    $(id).parentNode.classList.add("empty");
  }
  drawChart();
}

function failed(error) {
  if (mode === "error") return;
  session?.close();
  window.jepaDemo = { ready: false };
  controls("error");
  clear();
  state = goal = grab = null;
  draw();
  const reason =
    {
      E_INTEGRITY: "Asset verification failed.",
      E_FORMAT: "The module or file format is invalid.",
      E_SCHEMA: "The task or bundle record is invalid.",
      E_LIMIT: "An asset exceeds the local limit.",
      E_FETCH: "A local asset could not be loaded.",
      E_WORKER: "The planning worker stopped responding.",
    }[error?.code] ?? "The demo could not start.";
  say(`${reason} Check the local files and retry.`);
}

function guard(id) {
  if (session.generation !== id) throw problem("E_CANCELLED");
}

function begin(next) {
  const id = session.advance();
  controls(next);
  clear();
  state = [...tasks[index].start];
  draw();
  return id;
}

async function reset(id) {
  const reply = await session.call(id, "reset", { start: tasks[index].start });
  guard(id);
  state = reply.state;
  draw();
}

function changed() {
  $("task").textContent = custom ? "Custom goal" : `Task ${index + 1} of ${tasks.length}`;
  $("world").setAttribute(
    "aria-label",
    `Push-T arena. Goal origin at ${Math.round(goal[2])}, ${Math.round(goal[3])}.`
  );
}

async function openTask(at, message) {
  index = at % tasks.length;
  custom = false;
  goal = [...tasks[index].goal];
  changed();
  const id = begin("idle");
  await reset(id);
  guard(id);
  say(message || "Ready. Run the planner or move the goal.");
}

async function stop() {
  const message = mode === "benchmark" ? "Benchmark cancelled." : "Stopped.";
  const id = begin("idle");
  say(message);
  await reset(id);
}

async function runEpisode() {
  const id = begin("running");
  const task = tasks[index];
  const target = [...goal];
  say("Planning from the two images…");
  await reset(id);
  guard(id);
  for (let replan = 0; steps < BUDGET; replan++) {
    guard(id);
    const args = { goal: target, task: task.id, replan };
    if (replan === 0) args.state = task.start;
    const plan = await session.call(id, "plan", args);
    guard(id);
    check(hash(plan.hash) && plan.env.length === 25 && plan.imagined.length === 6, "E_WORKER");
    path = plan.path;
    showImage("obs", plan.obs);
    showImage("goal", plan.target);
    $("ms").textContent = `${plan.ms.toFixed(1)} ms`;
    $("hash").textContent = plan.hash;
    if (!actual.length) actual.push([0, plan.imagined[0]]);
    imagined.push(plan.imagined.map((d, k) => [steps + k * BLOCK, d]));
    draw();
    drawChart();
    say(`Executing plan ${replan + 1} of 2.`);
    await pause(400);
    guard(id);
    for (const action of plan.env) {
      guard(id);
      const measure = (steps + 1) % BLOCK === 0;
      const out = await session.call(id, "step", { action, goal: target, measure });
      guard(id);
      steps++;
      state = out.state;
      path = out.success ? [] : path.slice(1);
      if (measure) {
        actual.push([steps, out.distance]);
        drawChart();
      }
      $("steps").textContent = `${steps} / ${BUDGET}`;
      draw();
      if (out.success) {
        controls("done");
        say(`Goal reached in ${steps} steps.`);
        return;
      }
      await pause(60);
      guard(id);
    }
    if (steps < BUDGET) say("Replanning from the current image…");
  }
  controls("done");
  say("Not solved within 50 steps.");
}

async function benchmark(count = tasks.length) {
  check(Number.isInteger(count) && count >= 1 && count <= tasks.length, "E_INPUT");
  const selected = tasks.slice(0, count);
  const completed = [];
  const id = begin("benchmark");
  say(`Running ${count} built-in tasks…`);
  try {
    await reset(id);
    guard(id);
    for (const task of selected) {
      guard(id);
      const { success, hashes } = await session.call(id, "runTask", { task });
      guard(id);
      completed.push({ id: task.id, success, hashes });
      const solved = completed.filter(o => o.success).length;
      say(`Local benchmark · ${solved} solved in ${completed.length} of ${count} completed tasks.`);
    }
    controls("idle");
  } catch (error) {
    if (error.code !== "E_CANCELLED") throw error;
  }
  return completed;
}

function ui(action) {
  return () =>
    action().catch(error => {
      if (error.code !== "E_CANCELLED") failed(error);
    });
}
$("run").onclick = ui(() => (mode === "running" ? stop() : runEpisode()));
$("next").onclick = ui(() => openTask(index + 1));
$("bench").onclick = ui(() => (mode === "benchmark" ? stop() : benchmark()));

const arena = $("world");
function move(dx, dy) {
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  for (const [axis, delta] of [dx, dy].entries()) {
    const origin = goal[axis + 2];
    const moved = clamp(origin + delta, 80, 430);
    goal[axis] = clamp(goal[axis] + moved - origin, 22, 490);
    goal[axis + 2] = moved;
  }
  custom = true;
  changed();
  draw();
  say(`Custom goal at ${Math.round(goal[2])}, ${Math.round(goal[3])}. Run to test it.`);
}

arena.addEventListener("keydown", event => {
  const delta = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[event.key];
  if (!delta || !goal || mode === "loading") return;
  event.preventDefault();
  begin("idle");
  const unit = event.shiftKey ? 20 : 5;
  move(delta[0] * unit, delta[1] * unit);
});

function pointer(event) {
  const box = arena.getBoundingClientRect();
  return [((event.clientX - box.left) * 512) / box.width, ((event.clientY - box.top) * 512) / box.height];
}
arena.addEventListener("pointerdown", event => {
  if (!goal || mode === "loading" || !event.isPrimary || event.button !== 0) return;
  const [x, y] = pointer(event);
  if (Math.hypot(x - goal[2], y - goal[3]) > 130) return;
  begin("idle");
  grab = { x, y, id: event.pointerId };
  arena.setPointerCapture(event.pointerId);
  arena.classList.add("dragging");
  say("Move the goal, then run the planner.");
});
arena.addEventListener("pointermove", event => {
  if (!grab || grab.id !== event.pointerId) return;
  const [x, y] = pointer(event);
  move(x - grab.x, y - grab.y);
  grab.x = x;
  grab.y = y;
});
arena.addEventListener("lostpointercapture", () => {
  grab = null;
  arena.classList.remove("dragging");
});

async function boot() {
  controls("loading");
  draw();
  clear();
  say("Verifying local files…");
  const current = new Session(failed);
  session = current;
  const [{ meta, rows: loaded }, info] = await Promise.all([assets(false), current.call(0, "load")]);
  if (current !== session || mode === "error") return;
  check(info.bytes === meta.model.size && info.status === meta.status, "E_INTEGRITY");
  tasks = loaded;
  $("bytes").textContent = `${info.bytes.toLocaleString("en-US")} bytes`;
  const version = {
    "172c998122870513ccb5d5c5d4f8d71f3afb1040132c41e2199fe3b43bae9a03": "v1.1.0",
    bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772: "v1.0.0",
  }[meta.model.sha256];
  check(info.status !== "released" || version, "E_INTEGRITY");
  $("model-status").textContent = {
    candidate: "Unverified candidate",
    fixture: "Untuned fixture",
    released: `Verified release · ${version}`,
  }[info.status];
  $("futures").textContent = (info.samples * info.iters).toLocaleString("en-US");
  index = 0;
  custom = false;
  goal = [...tasks[0].goal];
  changed();
  const id = begin("loading");
  await reset(id);
  guard(id);
  controls("idle");
  say("Ready. Run the planner or move the goal.");
  window.jepaDemo = Object.freeze({ info: Object.freeze(info), benchmark, ready: true });
}
$("retry").onclick = ui(boot);
window.addEventListener("pagehide", () => session?.close());
window.addEventListener("pageshow", event => {
  if (event.persisted) ui(boot)();
});
ui(boot)();
