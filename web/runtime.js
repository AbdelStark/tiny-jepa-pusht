// Single-owner WASM binding for workers and headless replay.
export function problem(code) {
  return Object.assign(new Error(code), { code });
}

const requireInput = ok => {
  if (!ok) throw problem("E_INPUT");
};
const uint = (n, limit) => Number.isInteger(n) && n >= 0 && n < limit;
const IMAGE = 64 * 64 * 3;

function bytes(value) {
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  requireInput(ArrayBuffer.isView(value) && value.buffer instanceof ArrayBuffer);
  return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
}

export function vector(value, n) {
  requireInput((Array.isArray(value) || value instanceof Float64Array) && value.length === n);
  for (let i = 0; i < n; ++i) requireInput(Number.isFinite(value[i]));
  return value;
}

function budget(tuple, min) {
  requireInput(Array.isArray(tuple) && tuple.length === 4);
  const [s, k, i, std] = tuple;
  requireInput([s, k, i, std].every(Number.isInteger));
  if (s === 0 && k === 0 && i === 0 && std === 0) return;
  requireInput(
    k >= 2 && k <= s && s <= 1024 && i >= 0 && i <= 64 && s * i <= 16384 && std >= min && std <= 65535
  );
}

export class Runtime {
  #api;
  #model = 0;
  #allocations = new Map();
  #sims = new Set();
  #p = {};
  #closed = false;
  #active = false;

  static async load(wasm, model) {
    const input = bytes(model);
    if (input.length > 2 ** 21) throw problem("E_LIMIT");
    try {
      const { instance } = await WebAssembly.instantiate(bytes(wasm), {});
      return new Runtime(instance.exports, input);
    } catch (error) {
      if (error.code?.startsWith("E_")) throw error;
      throw problem("E_DEPENDENCY");
    }
  }

  constructor(api, model) {
    this.#api = api;
    const raw = bytes(model);
    if (!raw.length) throw problem("E_FORMAT");
    if (raw.length > 2 ** 21) throw problem("E_LIMIT");
    try {
      const b = this.#p;
      b.error = this.#allocate(256);
      const at = this.#allocate(raw.length);
      new Uint8Array(api.memory.buffer, at, raw.length).set(raw);
      this.#model = api.jepa_open(at, raw.length);
      if (!this.#model) this.#failure();
      this.#free(at);

      const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      const u16 = offset => view.getUint16(offset, true);
      const fields = [
        u16(48),
        u16(50),
        u16(52) * u16(54),
        u16(56),
        u16(58),
        u16(60),
        u16(62),
        u16(74),
        u16(76),
        (u16(6) >> 2) & 1,
        (u16(6) >> 1) & 1,
        raw.length,
      ];
      if (fields.some((value, i) => api.jepa_info(this.#model, i) !== value)) {
        throw problem("E_INTEGRITY");
      }
      const [size, latent, span, horizon, samples, elites, iters, initStd, minStd, smoke, proposal] = fields;
      this.info = Object.freeze({
        size,
        latent,
        span,
        horizon,
        samples,
        elites,
        iters,
        initStd,
        minStd,
        smoke: !!smoke,
        proposal: !!proposal,
        bytes: raw.length,
      });
      for (const [name, length] of Object.entries({
        obs: IMAGE,
        goal: IMAGE,
        actions: 100,
        env: 200,
        imagined: 12 * latent,
        goalZ: latent * 2,
        z: latent * 2,
        hash: 64,
        cost: 8,
        state: 56,
        target: 56,
      }))
        b[name] = this.#allocate(length);
      Object.freeze(this);
    } catch (error) {
      this.close();
      throw error;
    }
  }

  get memoryBytes() {
    this.#live();
    return this.#api.memory.buffer.byteLength;
  }

  #allocate(length) {
    const pointer = this.#api.jepa_alloc(length);
    if (!pointer) throw problem("E_LIMIT");
    this.#allocations.set(pointer, length);
    return pointer;
  }

  #free(at) {
    this.#api.jepa_dealloc(at, this.#allocations.get(at));
    this.#allocations.delete(at);
  }

  #failure() {
    const at = this.#p.error;
    const length = Math.min(256, this.#api.jepa_last_error(at, 256));
    const text = new TextDecoder().decode(new Uint8Array(this.#api.memory.buffer, at, length));
    throw problem(text.match(/^E_[A-Z_]+/)?.[0] ?? "E_INTERNAL");
  }

  #live() {
    if (this.#closed) throw problem("E_CLOSED");
    if (this.#active) throw problem("E_BUSY");
  }

  #call(fn) {
    this.#live();
    this.#active = true;
    try {
      return fn();
    } catch (error) {
      if (error instanceof WebAssembly.RuntimeError) {
        this.#closed = true; // Never re-enter a trapped instance, even to free it.
        throw problem("E_WORKER");
      }
      throw error;
    } finally {
      this.#active = false;
    }
  }

  // Never retain views across calls. A growing memory detaches every old buffer.
  #read(Type, at) {
    const length = this.#allocations.get(at) / Type.BYTES_PER_ELEMENT;
    return new Type(this.#api.memory.buffer, at, length).slice();
  }

  #image(at, image) {
    requireInput(
      image instanceof Uint8Array &&
        image.constructor === Uint8Array &&
        image.length === IMAGE &&
        image.buffer instanceof ArrayBuffer
    );
    new Uint8Array(this.#api.memory.buffer, at, IMAGE).set(image);
  }

  #state(at, state) {
    const values = vector(state, 7);
    new Float64Array(this.#api.memory.buffer, at, 7).set(values);
  }

  plan(obs, goal, seed, cem = [0, 0, 0, 0]) {
    return this.#call(() => {
      requireInput(typeof seed === "bigint" && seed >= 0n && seed < 2n ** 64n);
      budget(cem, this.info.minStd);
      const b = this.#p;
      this.#image(b.obs, obs);
      this.#image(b.goal, goal);
      if (
        this.#api.jepa_plan(
          this.#model,
          b.obs,
          b.goal,
          seed,
          ...cem,
          b.actions,
          b.env,
          b.imagined,
          b.goalZ,
          b.hash,
          b.cost
        ) !== 0
      )
        this.#failure();
      const env = this.#read(Int32Array, b.env);
      return {
        actions: this.#read(Int16Array, b.actions),
        env: Array.from({ length: 25 }, (_, i) => [env[2 * i] / 65536, env[2 * i + 1] / 65536]),
        imagined: this.#read(Int16Array, b.imagined),
        goalZ: this.#read(Int16Array, b.goalZ),
        hash: new TextDecoder().decode(this.#read(Uint8Array, b.hash)),
        cost: Number(this.#read(BigInt64Array, b.cost)[0]),
      };
    });
  }

  encode(image) {
    return this.#call(() => {
      const b = this.#p;
      this.#image(b.obs, image);
      if (this.#api.jepa_encode(this.#model, b.obs, b.z) !== 0) this.#failure();
      return this.#read(Int16Array, b.z);
    });
  }

  render(state) {
    return this.#call(() => {
      this.#state(this.#p.state, state);
      this.#api.sim_render(this.#p.state, 64, this.#p.obs);
      return this.#read(Uint8Array, this.#p.obs);
    });
  }

  reached(state, goal) {
    return this.#call(() => {
      this.#state(this.#p.state, state);
      this.#state(this.#p.target, goal);
      return this.#api.sim_success(this.#p.state, this.#p.target) === 1;
    });
  }

  simulator() {
    const handle = this.#call(() => this.#api.sim_new());
    if (!handle) throw problem("E_LIMIT");
    const use = fn => {
      if (!this.#sims.has(sim)) throw problem("E_CLOSED");
      return this.#call(fn);
    };
    const sim = Object.freeze({
      set: state =>
        use(() => {
          this.#state(this.#p.state, state);
          this.#api.sim_set_state(handle, this.#p.state);
        }),
      get: () =>
        use(() => {
          this.#api.sim_get_state(handle, this.#p.state);
          return Array.from(this.#read(Float64Array, this.#p.state));
        }),
      step: action =>
        use(() => {
          const [x, y] = vector(action, 2);
          this.#api.sim_step(handle, x, y);
        }),
      close: () => {
        if (!this.#closed && this.#sims.has(sim)) {
          this.#call(() => this.#api.sim_free(handle));
          this.#sims.delete(sim);
        }
      },
    });
    this.#sims.add(sim);
    return sim;
  }

  close() {
    if (this.#closed) return;
    this.#live();
    for (const sim of this.#sims) sim.close();
    if (this.#model) this.#api.jepa_close(this.#model);
    for (const pointer of this.#allocations.keys()) this.#free(pointer);
    this.#closed = true;
  }
}

export function planSeed(task, replan) {
  requireInput(uint(task, 2 ** 32) && uint(replan, 256));
  return (42n << 40n) ^ (BigInt(task) << 8n) ^ BigInt(replan);
}

export function latentDistance(a, b, at = 0) {
  requireInput(
    a instanceof Int16Array &&
      b instanceof Int16Array &&
      uint(at, a.length) &&
      b.length > 0 &&
      at + b.length <= a.length
  );
  let total = 0;
  for (let i = 0; i < b.length; i += 1) total += (a[at + i] - b[i]) ** 2;
  return Math.sqrt(total);
}

/** Local diagnostic only. The first frame precedes the settling step. */
export function runTask(rt, sim, task, budget = 50) {
  requireInput(Number.isInteger(budget) && budget > 0 && budget <= 50);
  sim.set(task.start);
  const goal = rt.render(task.goal);
  let frame = rt.render(task.start);
  const hashes = [];
  for (let step = 0, replan = 0; step < budget; replan += 1) {
    const plan = rt.plan(frame, goal, planSeed(task.id, replan));
    hashes.push(plan.hash);
    for (const action of plan.env) {
      sim.step(action);
      step += 1;
      if (rt.reached(sim.get(), task.goal)) return { success: true, steps: step, hashes };
      if (step >= budget) break;
    }
    if (step < budget) frame = rt.render(sim.get());
  }
  return { success: false, steps: budget, hashes };
}
