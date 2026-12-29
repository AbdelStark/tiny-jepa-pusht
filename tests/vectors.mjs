import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

export const read = path => {
  assert.match(path, /^(fixtures|models|web)\/[a-z0-9_]+\.[a-z]+$/);
  return readFile(new URL(`../${path}`, import.meta.url));
};
export const hash = bytes => createHash("sha256").update(bytes).digest("hex");
export async function verified(ref) {
  const bytes = await read(ref.path);
  assert.equal(bytes.length, ref.size);
  assert.equal(hash(bytes), ref.sha256);
  return new Uint8Array(bytes);
}

function compare(field, a, b) {
  assert.equal(a.length, b.length, `${field} length`);
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) throw new Error(`${field}[${i}] expected ${b[i]} found ${a[i]}`);
  }
}

export function checkPlan(rt, result, { plan, cem, env_q16 }) {
  compare("actions", result.actions, plan.actions);
  compare("goal", result.goalZ, plan.goal);
  compare("imagined", result.imagined, plan.imagined.flat());
  compare(
    "env_q16",
    result.env.flat().map(x => x * 65536),
    env_q16
  );
  assert.equal(result.hash, plan.hash, "hash");
  assert.equal(result.cost, plan.cost, "cost");
  const bytes = Buffer.alloc(100);
  for (const [i, v] of result.actions.entries()) bytes.writeInt16LE(v, 2 * i);
  assert.equal(hash(bytes), plan.hash, "recomputed hash");
  assert.deepEqual(
    [cem.samples, cem.elites, cem.iters, cem.init_std, cem.min_std],
    [rt.info.samples, rt.info.elites, rt.info.iters, rt.info.initStd, rt.info.minStd]
  );
}
