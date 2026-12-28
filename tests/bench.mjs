import assert from "node:assert/strict";
import { Runtime } from "../web/runtime.js";
import { checkPlan, hash, read, verified } from "./vectors.mjs";

const { models } = JSON.parse(await read("fixtures/golden.json"));
const { model, cases } = models.find(row => row.model.path === process.argv[2]);
const row = cases[1];
const obs = await verified(row.input.obs);
const goal = await verified(row.input.goal);
assert.ok(obs.every(x => x === 0) && goal.every(x => x === 255));
assert.equal(row.seed, "0");
const moduleBytes = await read("web/jepa_pusht.wasm");
const rt = await Runtime.load(moduleBytes, await verified(model));
try {
  const samples_ms = [];
  let peak_bytes = rt.memoryBytes;
  for (let i = -3; i < 20; i++) {
    const start = process.hrtime.bigint();
    const result = rt.plan(obs, goal, 0n);
    const elapsed = Number(process.hrtime.bigint() - start) / 1e6;
    if (i >= 0) samples_ms.push(elapsed);
    checkPlan(rt, result, row);
    peak_bytes = Math.max(peak_bytes, rt.memoryBytes);
  }
  console.log(JSON.stringify({ samples_ms, peak_bytes, runtime_sha256: hash(moduleBytes) }));
} finally {
  rt.close();
}
