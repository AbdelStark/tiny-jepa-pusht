import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { Runtime } from "../web/runtime.js";
import { checkPlan, hash, read, verified } from "./vectors.mjs";

const golden = JSON.parse(await read("fixtures/golden.json"));
const wasm = await read("web/jepa_pusht.wasm");
assert.equal(golden.schema, 1);
assert.equal(golden.kind, "golden");
let count = 0,
  failures = 0;
for (const { model, cases } of golden.models) {
  const rt = await Runtime.load(wasm, await verified(model));
  try {
    for (const row of cases) {
      const { input, seed, cem, plan } = row;
      try {
        const obs = input.kind === "pose" ? rt.render(input.start) : await verified(input.obs);
        const goal = input.kind === "pose" ? rt.render(input.goal) : await verified(input.goal);
        assert.equal(hash(obs), row.obs_sha256, `${input.kind}.observation`);
        assert.equal(hash(goal), row.goal_sha256, `${input.kind}.goal`);
        const result = rt.plan(obs, goal, BigInt(seed));
        checkPlan(rt, result, row);
        assert.deepEqual([...rt.encode(obs)], plan.imagined[0], "encode");
        count++;
      } catch (error) {
        failures++;
        console.error("E_PARITY", model.sha256, row.obs_sha256, row.goal_sha256, seed, cem, error.message);
      }
    }
  } finally {
    rt.close();
  }
}

const bad = JSON.parse(await read("fixtures/rejections.json"));
assert.equal(bad.schema, 1);
assert.equal(bad.kind, "rejections");
for (const test of bad.cases) {
  const source = await read(test.model);
  const bytes = Buffer.alloc(test.size ?? source.length);
  source.copy(bytes);
  Buffer.from(test.patch, "hex").copy(bytes, test.offset);
  if (test.rehash) {
    const digest = createHash("sha256").update(bytes.subarray(0, 16)).update(bytes.subarray(48)).digest();
    digest.copy(bytes, 16);
  }
  await assert.rejects(Runtime.load(wasm, bytes), { code: test.code }, test.name);
}
assert.equal(failures, 0);
console.log("Browser module matched", count, "plans and rejected", bad.cases.length, "malformed graphs.");
