import { evidence } from "./assets.js";

const $ = id => document.getElementById(id);
const pct = n => `${(n * 100).toFixed(1)}%`;
const points = x => (x > 0 ? "+" : "") + (x * 100).toFixed(1);
const interval = values => values.map(points).join(" to ");
const names = {
  primary: "v1.1",
  v1: "v1.0",
  proposal: "v1.1 proposal only",
  motor: "v1.1 motor only",
  "no-proposal": "v1.1, no proposal",
  "v1-proposal": "v1.0 proposal only",
  direct: "Straight pusher",
  "v1-narrow": "v1.0 narrow search",
  corrected: "v1.0 narrow + correction",
  "corrected-proposal": "v1.0 proposal + correction",
  mixed: "Mixed predictor",
  "mixed-corrected": "Mixed + correction",
};
const notes = {
  all: "Only v1.1 versus v1.0 was the primary comparison. The corrected controllers use hand-coded actuator equations and the mixed predictor uses extra simulated data.",
  move: "The T starts outside at least one object tolerance. Success requires moving the T and placing the pusher close to its goal.",
  near: "The T starts within both object tolerances. The pusher still needs to reach its goal, and contact can dislodge the T.",
  stress:
    "The straight pusher wins here. The generator pushes toward the block first, favoring this baseline. Every goal moves the T by at least 40 units or turns it by at least 40 degrees. Replaying the construction actions reached all 190 goals.",
};

function comparison(db) {
  const overall = db.reserve.differences["primary vs v1"].all;
  $("rate0").textContent = pct(db.reserve.results.v1.strata.all.task_mean);
  $("rate1").textContent = pct(db.reserve.results.primary.strata.all.task_mean);
  $("intro").textContent =
    `The gain was ${points(overall.demo_effect)} percentage points. The paired 95% interval spans ${interval(overall.interval)} points.`;
  for (const [id, label] of Object.entries(names)) {
    if (id !== "primary") $("contrast").add(new Option(label, id));
  }
  let group = "all";
  const buttons = [...$("groups").querySelectorAll("button")];
  const source = () => (group === "stress" ? db.stress : db.reserve);
  const subset = () => (group === "stress" ? "all" : group);
  function compare() {
    const control = $("contrast").value;
    const diff = source().differences[`primary vs ${control}`][subset()];
    $("effect").textContent =
      `The difference between v1.1 and ${names[control]} averaged ${points(diff.demo_effect)} percentage points (95% interval ${interval(diff.interval)}). v1.1 did better on ${diff.better} demonstrations and worse on ${diff.worse}.`;
    $("demos").innerHTML = diff.deltas
      .map((v, i) => {
        const height = Math.abs(v) * 50;
        const label = `Demo ${source().demos[i]}, ${points(v)} points`;
        return `<div title="${label}" role="img" aria-label="${label}">
        <svg viewBox="0 0 32 100" preserveAspectRatio="none">
          <rect x="4" y="${v < 0 ? 50 : 50 - height}" width="24" height="${height}" class="${v < 0 ? "negative" : "positive"}"/>
          <path d="M0 50h32" stroke="currentColor" stroke-width=".5"/>
        </svg><b>${v > 0 ? "+" : ""}${Math.round(v * 100)}</b><span>${source().demos[i]}</span></div>`;
      })
      .join("");
  }
  function rates(button) {
    group = button.dataset.key;
    for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
    $("pairGroup").textContent = button.textContent;
    const results = source().results;
    const key = subset();
    const seeds = group === "stress" ? "seed 42" : "seeds 42, 43 and 44";
    $("nobs").textContent = `${results.v1.strata[key].n} tasks · ${seeds} · Deterministic controls run once.`;
    $("rates").innerHTML = Object.entries(names)
      .map(([id, name]) => {
        const value = results[id].strata[key];
        return `<tr class="${id}"><th scope="row">${name}</th>
        <td class="bar"><svg aria-hidden="true"><rect width="${pct(value.task_mean)}" height="100%"/></svg></td>
        <td>${pct(value.task_mean)}</td><td>${value.success_by_seed.join(" / ")}</td></tr>`;
      })
      .join("");
    $("which").textContent = notes[group];
    compare();
  }
  for (const button of buttons) button.onclick = () => rates(button);
  $("stressLink").onclick = () => rates(buttons.find(b => b.dataset.key === "stress"));
  $("contrast").onchange = compare;
  rates(buttons[0]);
}

function forecasts(db) {
  const labels = {
    actual: "Original sequence",
    permuted: "Different episode",
    zero: "Zero control",
    reversed: "Reversed sequence",
    persistence: "Copy start",
  };
  function update() {
    const source = db.forecasts[$("forecastGroup").value];
    const row = source.results[$("forecastModel").value].same94;
    const rows = Object.entries(labels).map(([key, label]) => {
      const cells = row.nmse[key]
        .slice(1)
        .map(v => `<td>${v.toFixed(3)}</td>`)
        .join("");
      return `<tr class="${key}"><th scope="row">${label}</th>${cells}</tr>`;
    });
    $("forecast").innerHTML = rows.join("");
    $("reaction").textContent =
      "At step 25, the original commands beat the commands from another episode on " +
      pct(row.beats_permutation) +
      " of " +
      source.n +
      " tasks.";
  }
  $("forecastModel").onchange = $("forecastGroup").onchange = update;
  update();
}

function board(el, poses, goal, step) {
  const current = poses[Math.min(step, poses.length - 1)];
  const pos = s => `translate(${s[2]} ${s[3]}) rotate(${(s[4] * 180) / Math.PI})`;
  const block = "M-60 0H60V30H15V120H-15V30H-60Z";
  const path = poses
    .slice(0, step + 1)
    .map(s => `${s[0]},${s[1]}`)
    .join(" ");
  el.innerHTML = `<path d="${block}" transform="${pos(current)}" fill="#778899"/>
    <polyline points="${path}" fill="none" stroke="#4169e1" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="${current[0]}" cy="${current[1]}" r="15" fill="#4169e1"/>
    <g stroke="#008a17" fill="#008a17" fill-opacity=".08" stroke-width="4" stroke-dasharray="9 6">
      <path d="${block}" transform="${pos(goal)}"/><circle cx="${goal[0]}" cy="${goal[1]}" r="17"/>
    </g>`;
}

function replays(traces) {
  const choice = $("demoChoice"),
    frame = $("frame"),
    play = $("play");
  let timer = 0;
  for (const [i, v] of traces.entries()) {
    choice.add(
      new Option(`Task ${i + 1} · ${v.v1.hit ? "hit" : "miss"} / ${v.primary.hit ? "hit" : "miss"}`, i)
    );
  }
  choice.value = "7";
  function draw() {
    const task = traces[+choice.value],
      step = +frame.value;
    $("time").textContent = `${step} / 50`;
    for (const [i, key] of ["v1", "primary"].entries()) {
      const row = task[key],
        n = row.states.length - 1;
      const label = step >= n ? (row.hit ? `Hit at ${n}` : "Miss") : `Step ${step}`;
      $(`ok${i}`).textContent = label;
      $(`stage${i}`).setAttribute("aria-label", `${names[key]} pusher path and T pose. ${label}`);
      board($(`stage${i}`), row.states, task.goal, step);
    }
  }
  function pause() {
    clearInterval(timer);
    timer = 0;
    play.textContent = +frame.value === 50 ? "Replay" : "Play";
  }
  play.onclick = () => {
    if (timer) return pause();
    if (+frame.value === 50) frame.value = 0;
    draw();
    play.textContent = "Pause";
    timer = setInterval(() => {
      frame.value = +frame.value + 1;
      draw();
      if (+frame.value >= 50) pause();
    }, 100);
  };
  frame.oninput = () => {
    pause();
    draw();
  };
  choice.onchange = () => {
    frame.value = 50;
    pause();
    draw();
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  draw();
}

try {
  const data = await evidence();
  comparison(data);
  forecasts(data);
  replays(data.traces);
  for (const [label, hash] of [
    ["v1.0", data.v1],
    ["v1.1", data.primary],
    ["Local freeze", data.reserve.freeze],
    ["950 tasks", data.reserve.pairs_sha256],
    ["190 sources", data.stress.pairs_sha256],
  ]) {
    const dt = document.createElement("dt"),
      dd = document.createElement("dd");
    dt.textContent = `${label} SHA-256`;
    dd.textContent = hash;
    $("digests").append(dt, dd);
  }
  $("report").hidden = false;
  $("loading").hidden = true;
} catch {
  $("loading").textContent =
    "Could not verify the results. Reload the page or use the reproduction guide below.";
}
