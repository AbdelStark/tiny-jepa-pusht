// Checks that the WASM runtime reproduces the recorded golden plan byte for byte.
// Usage: node tests/parity.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Runtime } from "../web/runtime.js";

const read = (path) => readFile(new URL(`../${path}`, import.meta.url));
const golden = JSON.parse(await read("fixtures/golden.json"));
const wasm = await read("web/jepa_pusht.wasm");

for (const { model, cases } of golden) {
  const rt = await Runtime.load(wasm, await read(model));
  for (const { start, goal, seed, plan_sha256: expected } of cases) {
    const plan = rt.plan(rt.render(start), rt.render(goal), BigInt(seed));
    assert.equal(plan.hash, expected, `${model}, seed ${seed}`);
  }
  console.log(`${model}: ${cases.length} plans match`);
}
