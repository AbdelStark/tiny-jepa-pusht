import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { Runtime, runTask } from "../web/runtime.js";
import { hash } from "./vectors.mjs";

const json = async name => JSON.parse(await readFile(`web/${name}.json`));
const { rows: tasks } = await json("tasks");
const { rows, kind, schema } = await json("replays");
const stats = await json("comparison");
assert.deepEqual([schema, kind, rows.length], [1, "demo_replays", 50]);
assert.deepEqual(
  rows.map(r => r.id),
  tasks.map(t => t.id)
);
const wasm = await readFile("web/jepa_pusht.wasm");
for (const [name, path] of [
  ["primary", "web/model.jepa"],
  ["v1", "models/z96_int8.jepa"],
]) {
  const model = await readFile(path);
  assert.equal(hash(model), stats[name]);
  const rt = await Runtime.load(wasm, model);
  const sim = rt.simulator();
  try {
    let count = 0;
    for (const [index, task] of tasks.entries()) {
      const row = rows[index];
      const { states, hit, hashes } = row[name];
      assert.deepEqual(row.goal, task.goal.slice(0, 5));
      let step = 0;
      const check = () => {
        for (const [i, v] of sim.get().slice(0, 5).entries()) {
          assert.ok(Math.abs(states[step][i] - v) <= 0.00000501, `${name} pose ${task.id} at ${step}`);
        }
      };
      const tracking = {
        set(s) {
          sim.set(s);
        },
        get() {
          return sim.get();
        },
        step(a) {
          sim.step(a);
          step++;
          check();
        },
      };
      const outcome = runTask(rt, tracking, task);
      assert.deepEqual(outcome, { success: hit, steps: states.length - 1, hashes });
      for (let i = 0; i < 5; i++) assert.ok(Math.abs(states[0][i] - task.start[i]) <= 0.00000501);
      count += hashes.length;
    }
    console.log(name, count, "browser plans matched all 50 recorded paths and stopping steps.");
  } finally {
    sim.close();
    rt.close();
  }
}
