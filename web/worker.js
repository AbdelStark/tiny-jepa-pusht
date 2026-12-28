// Runs the simulator and planner off the main thread.
import { Runtime, latentDistance, planSeed, runTask } from "./runtime.js";

let rt, live, scratch;

const handlers = {
  async load() {
    const get = async (path) => {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
      return response.arrayBuffer();
    };
    rt = await Runtime.load(...(await Promise.all([get("jepa_pusht.wasm"), get("model.jepa")])));
    live = rt.simulator();
    scratch = rt.simulator();
    return rt.info;
  },

  reset({ start }) {
    live.set(start);
    return { state: live.get() };
  },

  plan({ goal, task, replan, state }) {
    const from = state ?? live.get();
    const obs = rt.render(from);
    const target = rt.render(goal);
    const started = performance.now();
    const plan = rt.plan(obs, target, planSeed(task, replan));
    const ms = performance.now() - started;
    // Simulator preview of the plan, for drawing only. The planner never sees it.
    scratch.set(live.get());
    const path = plan.env.map((a) => (scratch.step(a), scratch.get()));
    const blocks = rt.info.horizon + 1;
    const imagined = Array.from({ length: blocks }, (_, k) =>
      latentDistance(plan.imagined, plan.goalZ, k * rt.info.latent));
    return { env: plan.env, hash: plan.hash, ms, obs, target, path, imagined };
  },

  step({ action, goal, measure }) {
    live.step(action);
    const state = live.get();
    const out = { state, success: rt.reached(state, goal) };
    if (measure) out.distance = latentDistance(rt.encode(rt.render(state)), rt.encode(rt.render(goal)));
    return out;
  },

  runTask: ({ task }) => runTask(rt, scratch, task),
};

onmessage = async ({ data: { id, type, ...args } }) => {
  try {
    postMessage({ id, result: await handlers[type](args) });
  } catch (error) {
    postMessage({ id, error: String(error?.message ?? error) });
  }
};
