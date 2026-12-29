import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { planSeed, Runtime, runTask } from "../web/runtime.js";

const read = path => readFile(new URL(`../${path}`, import.meta.url));
const raw = await read("fixtures/random.jepa");
const wasm = await read("web/jepa_pusht.wasm");
const { instance } = await WebAssembly.instantiate(wasm, {});
const api = instance.exports;
const zero = new Uint8Array(12288);
const white = zero.map(() => 255);
const invalid = { code: "E_INPUT" };
const closed = { code: "E_CLOSED" };

for (const [failAt, code] of [
  [1, "E_LIMIT"],
  [2, "E_LIMIT"],
  [7, "E_LIMIT"],
  [0, "E_INTEGRITY"],
]) {
  const allocations = new Map();
  let calls = 0,
    models = 0;
  const tracked = {
    ...api,
    jepa_alloc(n) {
      if (++calls === failAt) return 0;
      const p = api.jepa_alloc(n);
      allocations.set(p, n);
      return p;
    },
    jepa_dealloc(p, n) {
      assert.equal(allocations.get(p), n);
      allocations.delete(p);
      api.jepa_dealloc(p, n);
    },
    jepa_open(p, n) {
      models++;
      return api.jepa_open(p, n);
    },
    jepa_info(p, i) {
      return !failAt && i === 1 ? 300 : api.jepa_info(p, i);
    },
    jepa_close(p) {
      models--;
      api.jepa_close(p);
    },
  };
  assert.throws(() => new Runtime(tracked, raw), { code });
  assert.equal(allocations.size, 0);
  assert.equal(models, 0);
}

const freed = [];
const runtime = new Runtime(
  {
    ...api,
    jepa_close(p) {
      freed.push("model");
      api.jepa_close(p);
    },
    sim_free(p) {
      freed.push("sim");
      api.sim_free(p);
    },
  },
  raw
);
for (const wrong of [
  null,
  [],
  zero.subarray(1),
  new Uint8Array(12289),
  new Uint8ClampedArray(12288),
  new Int8Array(12288),
  new Uint16Array(12288),
  new DataView(zero.buffer),
]) {
  assert.throws(() => runtime.encode(wrong), invalid);
  assert.throws(() => runtime.plan(zero, wrong, 1n), invalid);
}
for (const bad of [
  [1, 1, 1, 1],
  [0, 0, 1, 0],
  [300, 30, 65, 1],
  [20, 1, 0, 1],
  [2, 3, 1, 1],
  [2, 2, 1.1, 1],
  [512, 30, 64, 1],
  [2, 2, 0, 65536],
  [3, 2, 2],
  null,
]) {
  assert.throws(() => runtime.plan(zero, white, 5n, bad), invalid);
}
for (const seed of [0, "2", 2 ** 40, -1n, 2n ** 64n]) {
  assert.throws(() => runtime.plan(zero, white, seed), invalid);
}
assert.throws(() => planSeed(2 ** 32, 0), invalid);
assert.throws(() => planSeed(1, 256), invalid);
assert.equal(planSeed(5008, 1), (42n << 40n) ^ (5008n << 8n) ^ 1n);
const high = 9223372036854775813n;
const a = runtime.plan(zero, white, high);
const keep = structuredClone(a);
const before = runtime.memoryBytes;
api.memory.grow(1);
assert.ok(runtime.memoryBytes > before);
runtime.plan(white, zero, 0n, [2, 2, 0, 1]);
assert.deepEqual(a, keep);
assert.deepEqual(a, runtime.plan(zero, white, high, [0, 0, 0, 0]));
assert.deepEqual(a.imagined.slice(0, runtime.info.latent), runtime.encode(zero));
assert.deepEqual(a.goalZ, runtime.encode(white));

const sim = runtime.simulator();
const preview = runtime.simulator();
const origin = [90, 112, 234, 295, 0, 0, 0];
for (const s of [[], new Array(7), [...origin, 0], [NaN, ...origin.slice(1)], new Float32Array(7)]) {
  assert.throws(() => sim.set(s), invalid);
  assert.throws(() => runtime.render(s), invalid);
}
for (const action of [[0], [true, 0], [0, Infinity], [1, 2, 3]]) {
  assert.throws(() => sim.step(action), invalid);
}
sim.set(origin);
preview.set(origin);
const initial = sim.get();
preview.step([1, 1]);
assert.deepEqual(sim.get(), initial);
assert.notDeepEqual(preview.get(), initial);
preview.close();
preview.close();
assert.throws(() => preview.get(), closed);

const first = { id: 2, start: [90, 112, 234, 295, 0, 10, 0], goal: origin };
let rendered;
const fake = {
  render: state => state,
  reached: () => false,
  plan(frame) {
    rendered ??= frame;
    return { env: Array.from({ length: 25 }, () => [0, 0]), hash: "test" };
  },
};
assert.deepEqual(runTask(fake, sim, first), { success: false, steps: 50, hashes: ["test", "test"] });
assert.deepEqual(rendered, first.start);
runtime.close();
runtime.close();
assert.deepEqual(freed, ["sim", "sim", "model"]);
for (const method of [() => sim.get(), () => runtime.encode(zero), () => runtime.simulator()]) {
  assert.throws(method, closed);
}
const trapped = new Runtime(
  {
    ...api,
    jepa_encode() {
      throw new WebAssembly.RuntimeError();
    },
  },
  raw
);
assert.throws(() => trapped.encode(zero), { code: "E_WORKER" });
assert.throws(() => trapped.encode(zero), closed);
console.log("Verified module allocations, bounds, seeds, memory growth, simulator ownership and traps.");
