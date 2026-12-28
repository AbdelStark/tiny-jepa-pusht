const $ = (id) => document.getElementById(id);
const BUDGET = 50;
const BLOCK = 5;
const TEE = [
  [[-60, 0], [60, 0], [60, 30], [-60, 30]],
  [[-15, 30], [15, 30], [15, 120], [-15, 120]],
];

// --- Worker calls -----------------------------------------------------------------------
const worker = new Worker("worker.js", { type: "module" });
const pending = new Map();
let calls = 0;
worker.onmessage = ({ data: { id, result, error } }) => {
  const { resolve, reject } = pending.get(id);
  pending.delete(id);
  if (error) reject(new Error(error));
  else resolve(result);
};
const call = (type, args = {}) =>
  new Promise((resolve, reject) => {
    calls += 1;
    pending.set(calls, { resolve, reject });
    worker.postMessage({ id: calls, type, ...args });
  });

// --- State ------------------------------------------------------------------------------
let tasks, info, index = 0;
let task, state, goal, path = [], steps = 0, replan = 0;
let imagined = [], actual = [];
let token = 0; // bumped to cancel whatever is running

const say = (text) => { $("status").textContent = text; };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// --- Drawing ----------------------------------------------------------------------------
const world = $("world").getContext("2d");

function tee([x, y, angle], paint) {
  world.save();
  world.translate(x, y);
  world.rotate(angle);
  for (const polygon of TEE) {
    world.beginPath();
    polygon.forEach(([px, py]) => world.lineTo(px, py));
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
  tee(state.slice(2, 5), () => { world.fillStyle = "#8fa3b8"; world.fill(); });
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
    path.forEach((s) => world.lineTo(s[0], s[1]));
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
}

// --- Chart ------------------------------------------------------------------------------
const PLOT = { left: 40, right: 510, top: 12, bottom: 190 };
const xAt = (step) => PLOT.left + (step / BUDGET) * (PLOT.right - PLOT.left);
const relative = (d) => d / (actual[0]?.[1] || 1);

function drawChart() {
  const top = Math.max(1, ...[...imagined.flat(), ...actual].map(([, d]) => relative(d)));
  const yAt = (d) => PLOT.bottom - (relative(d) / top) * (PLOT.bottom - PLOT.top);
  const line = (points) => points.map(([s, d], i) => `${i ? "L" : "M"}${xAt(s)},${yAt(d)}`).join("");
  const dots = (points, name) =>
    points.map(([s, d]) => `<circle class="dot ${name}" cx="${xAt(s)}" cy="${yAt(d)}" r="4"/>`).join("");
  const ticks = [0, 10, 20, 30, 40, 50]
    .map((s) => `<text x="${xAt(s)}" y="208" text-anchor="middle">${s}</text>`).join("");
  const grid = [0, 0.5, 1].filter((v) => v <= top)
    .map((v) => {
      const y = PLOT.bottom - (v / top) * (PLOT.bottom - PLOT.top);
      return `<line class="grid" x1="${PLOT.left}" x2="${PLOT.right}" y1="${y}" y2="${y}"/>
        <text x="32" y="${y + 4}" text-anchor="end">${v * 100}%</text>`;
    }).join("");
  $("chart").innerHTML = grid + ticks +
    imagined.map((p) => `<path class="imagined" d="${line(p)}"/>${dots(p, "imagined")}`).join("") +
    (actual.length ? `<path class="actual" d="${line(actual)}"/>${dots(actual, "actual")}` : "");
  $("table").tBodies[0].innerHTML = rows()
    .map((r) => `<tr><td>${r.step}</td><td>${r.imagined}</td><td>${r.actual}</td></tr>`).join("");
}

function rows() {
  const percent = (hit) => (hit ? `${(100 * relative(hit[1])).toFixed(0)}%` : "–");
  const at = [...new Set([...imagined.flat(), ...actual].map(([s]) => s))].sort((a, b) => a - b);
  return at.map((step) => ({
    step,
    imagined: percent(imagined.flat().find(([s]) => s === step)),
    actual: percent(actual.find(([s]) => s === step)),
  }));
}

$("chart").addEventListener("pointermove", (event) => {
  const box = $("chart").getBoundingClientRect();
  const x = ((event.clientX - box.left) / box.width) * 520;
  const near = rows().sort((a, b) => Math.abs(xAt(a.step) - x) - Math.abs(xAt(b.step) - x))[0];
  $("tip").hidden = !near;
  if (!near) return;
  $("tip").textContent = `Step ${near.step}: imagined ${near.imagined}, actual ${near.actual}`;
  const left = (xAt(near.step) / 520) * box.width;
  $("tip").style.left = `${Math.min(left, box.width - $("tip").offsetWidth)}px`;
});
$("chart").addEventListener("pointerleave", () => { $("tip").hidden = true; });

// --- Episodes ---------------------------------------------------------------------------
async function reset(message) {
  token += 1;
  path = [];
  imagined = [];
  actual = [];
  steps = 0;
  replan = 0;
  ({ state } = await call("reset", { start: task.start }));
  $("steps").textContent = `0 / ${BUDGET}`;
  $("run").textContent = "Run";
  draw();
  drawChart();
  say(message);
}

function openTask(at) {
  index = at % tasks.length;
  task = tasks[index];
  goal = [...task.goal];
  return reset(`Held-out task ${index + 1} of ${tasks.length}. Press Run to plan from pixels.`);
}

async function runEpisode() {
  await reset("Planning…");
  const mine = token;
  $("run").textContent = "Stop";
  while (steps < BUDGET) {
    const plan = await call("plan", { goal, task: task.id, replan, state: replan ? undefined : task.start });
    if (mine !== token) return;
    replan += 1;
    path = plan.path;
    showImage("obs", plan.obs);
    showImage("goal", plan.target);
    $("ms").textContent = `${plan.ms.toFixed(0)} ms`;
    $("hash").textContent = plan.hash;
    if (!actual.length) actual.push([0, plan.imagined[0]]);
    imagined = [plan.imagined.map((d, k) => [steps + k * BLOCK, d])]; // the current forecast only
    draw();
    drawChart();
    say("Executing the first five steps, then replanning.");
    await pause(150);
    for (const action of plan.env.slice(0, BLOCK)) {
      const measure = (steps + 1) % BLOCK === 0;
      const out = await call("step", { action, goal, measure });
      if (mine !== token) return;
      steps += 1;
      state = out.state;
      path = path.slice(1);
      if (measure) { actual.push([steps, out.distance]); drawChart(); }
      $("steps").textContent = `${steps} / ${BUDGET}`;
      draw();
      if (out.success) {
        path = [];
        draw();
        $("run").textContent = "Run again";
        say(`Goal reached in ${steps} steps.`);
        return;
      }
      await pause(60);
      if (mine !== token) return;
    }
  }
  path = [];
  draw();
  $("run").textContent = "Run again";
  say(`Not solved within ${BUDGET} steps.`);
}

async function benchmark(count = tasks.length) {
  await openTask(index);
  const mine = token;
  $("bench").textContent = "Stop benchmark";
  const outcomes = [];
  for (const [i, t] of tasks.slice(0, count).entries()) {
    const { success, hashes } = await call("runTask", { task: t });
    if (mine !== token) break;
    outcomes.push({ id: t.id, success, hashes });
    const solved = outcomes.filter((o) => o.success).length;
    say(`Benchmark: ${solved} of ${i + 1} tasks solved.`);
  }
  $("bench").textContent = "Benchmark all tasks";
  return outcomes;
}

// --- Input ------------------------------------------------------------------------------
$("run").onclick = () => ($("run").textContent === "Stop" ? reset("Stopped.") : runEpisode());
$("next").onclick = () => openTask(index + 1);
$("bench").onclick = () => ($("bench").textContent === "Stop benchmark" ? reset("Benchmark stopped.") : benchmark());

let grab = null;
const pointer = (event) => {
  const box = $("world").getBoundingClientRect();
  return [((event.clientX - box.left) / box.width) * 512, ((event.clientY - box.top) / box.height) * 512];
};
$("world").addEventListener("pointerdown", (event) => {
  if (!goal) return;
  const [x, y] = pointer(event);
  if (Math.hypot(x - goal[2], y - goal[3]) > 130) return;
  grab = [x, y];
  $("world").setPointerCapture(event.pointerId);
  $("world").classList.add("dragging");
});
$("world").addEventListener("pointermove", (event) => {
  if (!grab) return;
  const [x, y] = pointer(event);
  const clamp = (v) => Math.min(430, Math.max(80, v));
  const [bx, by] = [clamp(goal[2] + x - grab[0]), clamp(goal[3] + y - grab[1])];
  goal[0] = Math.min(490, Math.max(22, goal[0] + bx - goal[2]));
  goal[1] = Math.min(490, Math.max(22, goal[1] + by - goal[3]));
  goal[2] = bx;
  goal[3] = by;
  grab = [x, y];
  draw();
});
const release = () => {
  if (!grab) return;
  grab = null;
  $("world").classList.remove("dragging");
  reset("Custom goal set. Press Run to plan towards it.");
};
$("world").addEventListener("pointerup", release);
$("world").addEventListener("pointercancel", release);

// --- Start ------------------------------------------------------------------------------
draw();
drawChart();
try {
  [info, tasks] = await Promise.all([call("load"), fetch("tasks.json").then((r) => r.json())]);
  $("bytes").textContent = `${(info.bytes / 1000).toFixed(0)} kB`;
  $("futures").textContent = (info.samples * info.iters).toLocaleString("en-US");
  await openTask(0);
  for (const id of ["run", "next", "bench"]) $(id).disabled = false;
  window.jepaDemo = { info, benchmark, ready: true };
} catch (error) {
  say(`The demo could not start: ${error.message}`);
}
