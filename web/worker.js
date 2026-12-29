// One immutable model and two independent simulators. Only reset and step touch the live world.

import { assets, check, fields, u32, validateTask } from "./assets.js";
import { latentDistance, planSeed, Runtime, runTask, vector } from "./runtime.js";

let rt,
  live,
  scratch,
  tasks,
  generation = 0;
let ready = false;
function dispose() {
  rt?.close();
  rt = live = scratch = tasks = undefined;
  ready = false;
}

const handlers = {
  async load(args) {
    fields(args, "");
    check(!rt, "E_BUSY");
    const { meta, rows, wasm, model } = await assets(true);
    rt = await Runtime.load(wasm, model);
    check(rt.info.smoke === (meta.status === "fixture"), "E_INTEGRITY");
    tasks = new Map(rows.map(t => [t.id, t]));
    live = rt.simulator();
    scratch = rt.simulator();
    const { bytes, latent, samples, iters, smoke } = rt.info;
    return { bytes, latent, samples, iters, smoke, status: meta.status };
  },

  reset(args) {
    fields(args, "start");
    live.set(args.start);
    ready = true;
    return { state: live.get() };
  },

  plan(args) {
    fields(args, Object.hasOwn(args, "state") ? "task replan goal state" : "task replan goal");
    const { task, replan, goal, state } = args;
    check(ready && tasks.has(task), "E_INPUT");
    const seed = planSeed(task, replan);
    const obs = rt.render(state === undefined ? live.get() : state);
    const target = rt.render(goal);
    const started = performance.now();
    const plan = rt.plan(obs, target, seed);
    const ms = performance.now() - started;
    scratch.set(live.get());
    const path = plan.env.map(a => {
      scratch.step(a);
      return scratch.get();
    });
    const imagined = Array.from({ length: 6 }, (_, k) =>
      latentDistance(plan.imagined, plan.goalZ, k * rt.info.latent)
    );
    return { env: plan.env, hash: plan.hash, ms, obs, target, path, imagined };
  },

  step(args) {
    fields(args, "action goal measure");
    check(ready && typeof args.measure === "boolean", "E_INPUT");
    vector(args.goal, 7);
    live.step(args.action);
    const state = live.get();
    const distance = args.measure
      ? latentDistance(rt.encode(rt.render(state)), rt.encode(rt.render(args.goal)))
      : null;
    return { state, success: rt.reached(state, args.goal), distance };
  },

  runTask(args) {
    fields(args, "task");
    const task = validateTask(args.task);
    const source = tasks.get(task.id);
    check(source && ["start", "goal"].every(k => source[k].every((v, i) => task[k][i] === v)), "E_INPUT");
    return runTask(rt, scratch, source);
  },
};

async function receive(data) {
  const id = u32(data?.id) ? data.id : 0;
  const gen = u32(data?.generation) ? data.generation : 0;
  try {
    fields(data, "id generation type args");
    check(
      u32(data.id) &&
        u32(data.generation) &&
        typeof data.type === "string" &&
        Object.hasOwn(handlers, data.type),
      "E_INPUT"
    );
    check(gen >= generation, "E_CANCELLED");
    if (gen > generation) {
      generation = gen;
      ready = false;
    }
    check(rt || data.type === "load", "E_CLOSED");
    const result = await handlers[data.type](data.args);
    postMessage({ id, generation: gen, result });
  } catch (error) {
    const code = /^E_[A-Z_]+$/.test(error?.code) ? error.code : "E_WORKER";
    if (data?.type === "load" || code === "E_WORKER") dispose();
    postMessage({
      id,
      generation: gen,
      error: {
        schema: 1,
        kind: "error",
        code,
        field: null,
        stage: data?.type === "load" ? "load" : "demo",
        message: "Demo request failed.",
        retryable: false,
        run_id: null,
      },
    });
  }
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(() => receive(data));
};
self.onmessageerror = () => {
  dispose();
  close();
};
