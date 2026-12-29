import assert from "node:assert/strict";
import { validateTask } from "../web/assets.js";
import { Session } from "../web/session.js";

let worker, timer;
const timers = new Map();
const failures = [];
globalThis.Worker = class {
  constructor() {
    worker = this;
  }
  postMessage(data) {
    this.last = data;
  }
  terminate() {
    this.closed = true;
  }
  deliver(request) {
    this.onmessage({ data: { id: request.id, generation: request.generation, result: "ok" } });
  }
};
globalThis.setTimeout = (call, delay) => {
  assert.equal(delay, 30000);
  timer = { call };
  timers.set(timer, call);
  return timer;
};
globalThis.clearTimeout = id => timers.delete(id);

for (const type of ["reset", "plan", "step", "runTask"]) {
  const s = new Session(error => failures.push(error.code));
  const pending = assert.rejects(s.call(0, type), { code: "E_CANCELLED" });
  const stale = worker.last;
  const next = s.advance();
  const live = s.call(next, "reset");
  worker.deliver(stale);
  worker.deliver(worker.last);
  await pending;
  assert.equal(await live, "ok");
  await assert.rejects(s.call(0, "step"), { code: "E_CANCELLED" });
  assert.equal(timers.size, 0);
  s.close();
  assert.ok(worker.closed);
  await assert.rejects(s.call(next, "plan"), { code: "E_CLOSED" });
}
for (const type of ["crash", "timeout", "invalid"]) {
  const s = new Session(error => failures.push(error.code));
  const results = ["reset", "plan"].map(kind => assert.rejects(s.call(0, kind), { code: "E_WORKER" }));
  if (type === "timeout") timer.call();
  if (type === "crash") worker.onerror({ preventDefault() {} });
  if (type === "invalid") worker.onmessage({ data: { id: "bad" } });
  await Promise.all(results);
  assert.equal(timers.size, 0);
  assert.ok(worker.closed);
  worker.deliver(worker.last);
  s.close();
}
assert.deepEqual(failures, ["E_WORKER", "E_WORKER", "E_WORKER"]);
const pose = [-21, 580, 80, 40, 0, 0, 0];
validateTask({ id: 42, start: pose, goal: pose });
for (const start of [[0], [1, 1, 1, 1, 2 * Math.PI, 1, 1], [1, 1, 1, 1, -1, 1, 1], [NaN, ...pose.slice(1)]]) {
  assert.throws(() => validateTask({ id: 0, start, goal: pose }));
}
console.log("Verified superseded requests, timeout, invalid replies and worker teardown.");
