// Typed wrapper over the WASM exports. Works in browsers, workers and Node.

export class Runtime {
  static async load(wasmBytes, modelBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new Runtime(instance.exports, new Uint8Array(modelBytes));
  }

  constructor(api, modelBytes) {
    this.api = api;
    const at = api.jepa_alloc(modelBytes.length);
    new Uint8Array(api.memory.buffer, at, modelBytes.length).set(modelBytes);
    this.model = api.jepa_open(at, modelBytes.length);
    api.jepa_dealloc(at, modelBytes.length);
    if (!this.model) throw new Error(this.lastError());

    const [size, latent, span, horizon, samples, elites, iters, , , smoke, proposal, bytes] =
      Array.from({ length: 12 }, (_, i) => api.jepa_info(this.model, i));
    this.info = { size, latent, span, horizon, samples, elites, iters, smoke: !!smoke, proposal: !!proposal, bytes };

    const steps = span * horizon;
    const image = size * size * 3;
    this.buffers = {};
    for (const [name, length] of Object.entries({
      obs: image, goal: image, actions: steps * 2, env: steps * 4, imagined: (horizon + 1) * latent * 2,
      warm: steps * 2, goalZ: latent * 2, z: latent * 2, hash: 64, cost: 8, state: 56, target: 56,
    })) {
      this.buffers[name] = api.jepa_alloc(length);
    }
  }

  lastError() {
    const at = this.api.jepa_alloc(256);
    const n = Math.min(256, this.api.jepa_last_error(at, 256));
    const text = new TextDecoder().decode(new Uint8Array(this.api.memory.buffer, at, n));
    this.api.jepa_dealloc(at, 256);
    return text;
  }

  // Memory can grow during a call, so views are created after it and copied out.
  read(Type, name, length) {
    return new Type(this.api.memory.buffer, this.buffers[name], length).slice();
  }

  write(name, values) {
    new values.constructor(this.api.memory.buffer, this.buffers[name], values.length).set(values);
  }

  /**
   * Plans between two size x size RGB images. `warm` is the unexecuted rest of the previous
   * plan's `actions`, if any; the new plan then keeps the same arrival time.
   */
  plan(obs, goal, seed, warm = new Int16Array()) {
    const { latent, span, horizon } = this.info;
    const steps = warm.length || span * horizon;
    const b = this.buffers;
    this.write("obs", obs);
    this.write("goal", goal);
    this.write("warm", warm);
    const status = this.api.jepa_plan(
      this.model, b.obs, b.goal, BigInt.asUintN(64, BigInt(seed)), 0, 0, 0, 0, b.warm, warm.length,
      b.actions, b.env, b.imagined, b.goalZ, b.hash, b.cost,
    );
    if (status !== 0) throw new Error(this.lastError());
    const env = Array.from(this.read(Int32Array, "env", steps), (q) => q / 65536);
    return {
      actions: this.read(Int16Array, "actions", steps),
      env: Array.from({ length: env.length / 2 }, (_, i) => [env[2 * i], env[2 * i + 1]]),
      imagined: this.read(Int16Array, "imagined", (steps / span + 1) * latent),
      goalZ: this.read(Int16Array, "goalZ", latent),
      hash: new TextDecoder().decode(this.read(Uint8Array, "hash", 64)),
      cost: Number(this.read(BigInt64Array, "cost", 1)[0]),
    };
  }

  encode(image) {
    this.write("obs", image);
    if (this.api.jepa_encode(this.model, this.buffers.obs, this.buffers.z) !== 0) throw new Error(this.lastError());
    return this.read(Int16Array, "z", this.info.latent);
  }

  render(state) {
    const { size } = this.info;
    this.write("state", Float64Array.from(state));
    this.api.sim_render(this.buffers.state, size, this.buffers.obs);
    return this.read(Uint8Array, "obs", size * size * 3);
  }

  reached(state, goal) {
    this.write("state", Float64Array.from(state));
    this.write("target", Float64Array.from(goal));
    return this.api.sim_success(this.buffers.state, this.buffers.target) === 1;
  }

  simulator() {
    const sim = this.api.sim_new();
    return {
      set: (state) => {
        this.write("state", Float64Array.from(state));
        this.api.sim_set_state(sim, this.buffers.state);
      },
      get: () => {
        this.api.sim_get_state(sim, this.buffers.state);
        return Array.from(this.read(Float64Array, "state", 7));
      },
      step: ([x, y]) => this.api.sim_step(sim, x, y),
    };
  }
}

/** Seed used by the Python evaluator for the same task and replan index. */
export const planSeed = (task, replan) => (42n << 40n) ^ (BigInt(task) << 8n) ^ BigInt(replan);

export const latentDistance = (a, b, at = 0) => {
  let total = 0;
  for (let i = 0; i < b.length; i += 1) total += (a[at + i] - b[i]) ** 2;
  return Math.sqrt(total);
};

/** Runs one task, replanning after every action block. Returns whether the goal was reached. */
export function runTask(rt, sim, task, budget = 50) {
  sim.set(task.start);
  const goal = rt.render(task.goal);
  // The first observation is the recorded start frame, before the settling physics step.
  let frame = rt.render(task.start);
  const hashes = [];
  let warm;
  for (let step = 0, replan = 0; step < budget; replan += 1) {
    const plan = rt.plan(frame, goal, planSeed(task.id, replan), warm);
    hashes.push(plan.hash);
    warm = plan.actions.slice(rt.info.span);
    for (const action of plan.env.slice(0, rt.info.span / 2)) {
      sim.step(action);
      step += 1;
      if (rt.reached(sim.get(), task.goal)) return { success: true, steps: step, hashes };
      if (step >= budget) break;
    }
    frame = rt.render(sim.get());
  }
  return { success: false, steps: budget, hashes };
}
