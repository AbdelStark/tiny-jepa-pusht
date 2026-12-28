import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { Runtime } from "../web/runtime.js";

const read = (path) => {
  assert.match(path, /^(fixtures|models|web)\/[a-z0-9_]+\.[a-z]+$/);
  return readFile(new URL(`../` + path, import.meta.url));
};
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
async function verified(ref) {
  const bytes = await read(ref.path);
  assert.equal(bytes.length, ref.size);
  assert.equal(hash(bytes), ref.sha256);
  return new Uint8Array(bytes);
}

function compare(field, a, b) {
  assert.equal(a.length, b.length, field + " length");
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) throw new Error(`${field}[${i}] expected ${b[i]} found ${a[i]}`);
  }
}

const golden = JSON.parse(await read("fixtures/golden.json"));
const wasm = await read("web/jepa_pusht.wasm");
assert.equal(golden.schema, 1);
assert.equal(golden.kind, "golden");
let count = 0, failures = 0;
for (const {model, cases} of golden.models) {
  const rt = await Runtime.load(wasm, await verified(model));
  try {
    for (const row of cases) {
      const {input,seed,cem,plan} = row;
      try {
        const obs = input.kind === "pose" ? rt.render(input.start) : await verified(input.obs);
        const goal = input.kind === "pose" ? rt.render(input.goal) : await verified(input.goal);
        assert.equal(hash(obs), row.obs_sha256, input.kind + ".observation");
        assert.equal(hash(goal), row.goal_sha256, input.kind + ".goal");
        const result = rt.plan(obs,goal,BigInt(seed));
        compare("actions",result.actions,plan.actions);
        compare("goal",result.goalZ,plan.goal);
        compare("imagined",result.imagined,plan.imagined.flat());
        compare("env_q16",result.env.flat().map(x => x * 65536),row.env_q16);
        compare("encode",rt.encode(obs),plan.imagined[0]);
        assert.equal(result.hash, plan.hash, "hash");
        assert.equal(result.cost, plan.cost, "cost");
        const bytes = Buffer.alloc(100);
        result.actions.forEach((v,i) => bytes.writeInt16LE(v,2*i));
        assert.equal(hash(bytes),plan.hash,"recomputed hash");
        assert.deepEqual([cem.samples,cem.elites,cem.iters,cem.init_std,cem.min_std],
          [rt.info.samples,rt.info.elites,rt.info.iters,rt.info.initStd,rt.info.minStd]);
        count++;
      } catch (error) {
        failures++;
        console.error("E_PARITY", model.sha256, row.obs_sha256, row.goal_sha256, seed, cem, error.message);
      }
    }
  } finally { rt.close(); }
}

const bad = JSON.parse(await read("fixtures/rejections.json"));
assert.equal(bad.schema,1);
assert.equal(bad.kind,"rejections");
for (const test of bad.cases) {
  const source = await read(test.model);
  const bytes = Buffer.alloc(test.size ?? source.length);
  source.copy(bytes);
  Buffer.from(test.patch,"hex").copy(bytes,test.offset);
  if (test.rehash) {
    const digest = createHash("sha256").update(bytes.subarray(0,16)).update(bytes.subarray(48)).digest();
    digest.copy(bytes,16);
  }
  await assert.rejects(Runtime.load(wasm,bytes), { code:test.code }, test.name);
}
assert.equal(failures,0);
console.log("Browser module matched", count, "plans and rejected", bad.cases.length, "malformed graphs.");
