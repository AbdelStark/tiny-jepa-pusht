(async function () {
  const worldCanvas = document.getElementById("world");
  const latentCanvas = document.getElementById("latent");
  const worldCtx = worldCanvas.getContext("2d");
  const latentCtx = latentCanvas.getContext("2d");
  const seed = 42;
  let state = PushT.createState(seed);
  let steps = 0;
  let running = false;
  let dragging = false;
  let wasm = null;

  document.getElementById("seed-label").textContent = String(seed);

  function drawWorld() {
    PushT.draw(worldCtx, state, worldCanvas.width, true);
    document.getElementById("step-count").textContent = steps + " / 50";
    document.getElementById("success-flag").textContent = PushT.success(state) ? "yes" : "no";
  }

  function imageBytes(goalView) {
    const image = PushT.renderPixels(state, 64, goalView);
    const rgb = new Uint8Array(64 * 64 * 3);
    for (let i = 0, p = 0; i < image.data.length; i += 4, p += 3) {
      rgb[p] = image.data[i];
      rgb[p + 1] = image.data[i + 1];
      rgb[p + 2] = image.data[i + 2];
    }
    return rgb;
  }

  function writeBytes(bytes) {
    const ptr = wasm.jepa_alloc(bytes.length);
    new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  }

  function planOnce() {
    const obs = imageBytes(false);
    const goal = imageBytes(true);
    const obsPtr = writeBytes(obs);
    const goalPtr = writeBytes(goal);
    const status = wasm.jepa_plan(obsPtr, goalPtr, obs.length, BigInt(seed + steps));
    wasm.jepa_dealloc(obsPtr, obs.length);
    wasm.jepa_dealloc(goalPtr, goal.length);
    if (status !== 0) {
      throw new Error("planner failed");
    }
    const count = wasm.jepa_action_count();
    const actionPtr = wasm.jepa_alloc(count * 2);
    wasm.jepa_copy_actions(actionPtr, count);
    const view = new DataView(wasm.memory.buffer, actionPtr, count * 2);
    const actions = [];
    for (let i = 0; i < count; i += 1) {
      actions.push(view.getInt16(i * 2, true) / 32767);
    }
    wasm.jepa_dealloc(actionPtr, count * 2);

    const hashPtr = wasm.jepa_alloc(64);
    wasm.jepa_copy_hash(hashPtr, 64);
    const hash = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, hashPtr, 64)).replace(/\0+$/, "");
    wasm.jepa_dealloc(hashPtr, 64);
    document.getElementById("plan-hash").textContent = hash;
    document.getElementById("cost-line").textContent = "Best latent cost: " + wasm.jepa_best_cost();

    const imaginedLen = wasm.jepa_imagined_len();
    const imaginedPtr = wasm.jepa_alloc(imaginedLen * 4);
    wasm.jepa_copy_imagined(imaginedPtr, imaginedLen);
    const imagined = new Int32Array(wasm.memory.buffer, imaginedPtr, imaginedLen).slice();
    wasm.jepa_dealloc(imaginedPtr, imaginedLen * 4);
    drawLatent(imagined);
    return actions;
  }

  function clearPlanView() {
    latentCtx.fillStyle = "#f7f1e4";
    latentCtx.fillRect(0, 0, latentCanvas.width, latentCanvas.height);
    document.getElementById("plan-hash").textContent = "—";
    document.getElementById("cost-line").textContent = "Best latent cost: —";
  }

  function drawLatent(flat) {
    const latentDim = 32;
    const points = [];
    for (let i = 0; i < flat.length; i += latentDim) {
      points.push([flat[i], flat[i + 1]]);
    }
    latentCtx.fillStyle = "#f7f1e4";
    latentCtx.fillRect(0, 0, latentCanvas.width, latentCanvas.height);
    if (!points.length) return;
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const pad = 28;
    function proj(p) {
      const x = pad + ((p[0] - minX) / Math.max(1, maxX - minX)) * (latentCanvas.width - pad * 2);
      const y = pad + ((p[1] - minY) / Math.max(1, maxY - minY)) * (latentCanvas.height - pad * 2);
      return [x, y];
    }
    latentCtx.strokeStyle = "#2f5fbf";
    latentCtx.lineWidth = 2;
    latentCtx.beginPath();
    points.forEach((point, index) => {
      const [x, y] = proj(point);
      if (index === 0) latentCtx.moveTo(x, y);
      else latentCtx.lineTo(x, y);
    });
    latentCtx.stroke();
    points.forEach((point, index) => {
      const [x, y] = proj(point);
      latentCtx.fillStyle = index === points.length - 1 ? "#9a4b12" : "#1b1712";
      latentCtx.beginPath();
      latentCtx.arc(x, y, 5, 0, Math.PI * 2);
      latentCtx.fill();
    });
  }

  async function stepPlan(animate) {
    if (!wasm || steps >= 50 || PushT.success(state)) return;
    const actions = planOnce();
    for (let i = 0; i < actions.length && steps < 50 && !PushT.success(state); i += 2) {
      if (animate && !running) break;
      PushT.step(state, [actions[i], actions[i + 1]]);
      steps += 1;
      drawWorld();
      if (animate) {
        await new Promise((resolve) => setTimeout(resolve, 80));
      }
    }
    drawWorld();
  }

  async function runLoop() {
    running = true;
    while (running && steps < 50 && !PushT.success(state)) {
      await stepPlan(true);
    }
    running = false;
  }

  worldCanvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    worldCanvas.setPointerCapture(event.pointerId);
    moveGoal(event);
  });
  worldCanvas.addEventListener("pointermove", (event) => {
    if (dragging) moveGoal(event);
  });
  worldCanvas.addEventListener("pointerup", () => {
    dragging = false;
  });

  function moveGoal(event) {
    const rect = worldCanvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * PushT.WORLD;
    const y = ((event.clientY - rect.top) / rect.height) * PushT.WORLD;
    state.goalBlock = [x, y];
    state.goalAgent = [x, y + 60];
    drawWorld();
  }

  document.getElementById("btn-reset").onclick = () => {
    running = false;
    steps = 0;
    state = PushT.createState(seed);
    clearPlanView();
    drawWorld();
  };
  document.getElementById("btn-step").onclick = () => stepPlan(false);
  document.getElementById("btn-run").onclick = () => runLoop();
  document.getElementById("btn-stop").onclick = () => {
    running = false;
  };

  clearPlanView();
  drawWorld();

  try {
    const wasmBytes = await fetch("jepa_pusht.wasm").then((r) => r.arrayBuffer());
    const modelBytes = new Uint8Array(await fetch("smoke.jepa").then((r) => r.arrayBuffer()));
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    wasm = instance.exports;
    const modelPtr = writeBytes(modelBytes);
    if (wasm.jepa_load(modelPtr, modelBytes.length) !== 0) {
      throw new Error("failed to load smoke.jepa");
    }
    wasm.jepa_dealloc(modelPtr, modelBytes.length);
    document.getElementById("runtime-label").textContent = "WASM ready";
    document.getElementById("byte-count").textContent = formatBytes(wasm.jepa_model_bytes());
  } catch (err) {
    document.getElementById("runtime-label").textContent = "WASM unavailable";
    document.getElementById("plan-hash").textContent = String(err);
  }

  function formatBytes(n) {
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }
})();
