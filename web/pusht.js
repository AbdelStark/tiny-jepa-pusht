(function (global) {
  const WORLD = 512;
  const SUCCESS_POS = 20;
  const SUCCESS_ANGLE = Math.PI / 9;

  function wrap(angle) {
    return ((angle + Math.PI) % (2 * Math.PI)) - Math.PI;
  }

  function createState(seed) {
    const rng = mulberry32(seed);
    const agent = [80 + rng() * 350, 80 + rng() * 350];
    const block = [140 + rng() * 230, 140 + rng() * 230];
    const angle = rng() * Math.PI * 2 - Math.PI;
    const goalBlock = [140 + rng() * 230, 140 + rng() * 230];
    const goalAngle = rng() * Math.PI * 2 - Math.PI;
    return {
      agent,
      block,
      angle,
      goalBlock,
      goalAngle,
      goalAgent: [goalBlock[0], goalBlock[1] + 60],
    };
  }

  function mulberry32(seed) {
    let t = seed >>> 0;
    return function () {
      t += 0x6d2b79f5;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  function step(state, action) {
    const ax = Math.max(-1, Math.min(1, action[0]));
    const ay = Math.max(-1, Math.min(1, action[1]));
    state.agent[0] = clamp(state.agent[0] + ax * 18, 20, WORLD - 20);
    state.agent[1] = clamp(state.agent[1] + ay * 18, 20, WORLD - 20);
    const dx = state.block[0] - state.agent[0];
    const dy = state.block[1] - state.agent[1];
    const dist = Math.hypot(dx, dy);
    if (dist < 55) {
      const scale = 12 * (1 - dist / 55);
      state.block[0] = clamp(state.block[0] + ax * scale, 40, WORLD - 40);
      state.block[1] = clamp(state.block[1] + ay * scale, 40, WORLD - 40);
      state.angle = wrap(state.angle + 0.04 * (ax - ay));
    }
  }

  function success(state) {
    const pos = Math.hypot(
      state.agent[0] - state.goalAgent[0],
      state.agent[1] - state.goalAgent[1],
      state.block[0] - state.goalBlock[0],
      state.block[1] - state.goalBlock[1]
    );
    return pos < SUCCESS_POS && Math.abs(wrap(state.angle - state.goalAngle)) < SUCCESS_ANGLE;
  }

  function clamp(value, lo, hi) {
    return Math.max(lo, Math.min(hi, value));
  }

  function draw(ctx, state, size, showGoal) {
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = "#f5f5f5";
    ctx.fillRect(0, 0, size, size);
    const scale = size / WORLD;
    if (showGoal) {
      drawTee(ctx, state.goalBlock, state.goalAngle, scale, "rgba(63,154,90,0.35)", true);
    }
    drawTee(ctx, state.block, state.angle, scale, "#778899", false);
    ctx.beginPath();
    ctx.fillStyle = "#4169e1";
    ctx.arc(state.agent[0] * scale, state.agent[1] * scale, Math.max(3, 15 * scale), 0, Math.PI * 2);
    ctx.fill();
  }

  function drawTee(ctx, center, angle, scale, color, outline) {
    ctx.save();
    ctx.translate(center[0] * scale, center[1] * scale);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.strokeStyle = "#3f9a5a";
    ctx.lineWidth = 2;
    rect(ctx, 0, -20 * scale, 120 * scale, 30 * scale, outline);
    rect(ctx, 0, 20 * scale, 30 * scale, 80 * scale, outline);
    ctx.restore();
  }

  function rect(ctx, cx, cy, w, h, outline) {
    if (outline) {
      ctx.strokeRect(cx - w / 2, cy - h / 2, w, h);
    } else {
      ctx.fillRect(cx - w / 2, cy - h / 2, w, h);
    }
  }

  function renderPixels(state, size, goalView) {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const view = goalView
      ? {
          agent: state.goalAgent,
          block: state.goalBlock,
          angle: state.goalAngle,
          goalBlock: state.goalBlock,
          goalAngle: state.goalAngle,
          goalAgent: state.goalAgent,
        }
      : state;
    draw(ctx, view, size, false);
    return ctx.getImageData(0, 0, size, size);
  }

  global.PushT = {
    WORLD,
    createState,
    step,
    success,
    draw,
    renderPixels,
  };
})(window);
