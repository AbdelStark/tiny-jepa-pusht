import { readFileSync, writeFileSync } from "node:fs";

const [wasmPath, modelPath, obsPath, goalPath, seedText, outPath] = process.argv.slice(2);
if (!outPath) {
  console.error("usage: node run_wasm_plan.mjs wasm model obs goal seed out");
  process.exit(1);
}

const wasmBytes = readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const api = instance.exports;
const memory = api.memory;

function writeBytes(bytes) {
  const ptr = api.jepa_alloc(bytes.length);
  new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
}

const model = readFileSync(modelPath);
const obs = readFileSync(obsPath);
const goal = readFileSync(goalPath);
const modelPtr = writeBytes(model);
if (api.jepa_load(modelPtr, model.length) !== 0) {
  throw new Error("wasm jepa_load failed");
}
const obsPtr = writeBytes(obs);
const goalPtr = writeBytes(goal);
const seed = BigInt(seedText);
if (api.jepa_plan(obsPtr, goalPtr, obs.length, seed) !== 0) {
  throw new Error("wasm jepa_plan failed");
}

const actionCount = api.jepa_action_count();
const actionPtr = api.jepa_alloc(actionCount * 2);
api.jepa_copy_actions(actionPtr, actionCount);
const actionBytes = Buffer.from(new Uint8Array(memory.buffer, actionPtr, actionCount * 2));
writeFileSync(outPath, actionBytes);

const hashPtr = api.jepa_alloc(64);
api.jepa_copy_hash(hashPtr, 64);
const hash = Buffer.from(new Uint8Array(memory.buffer, hashPtr, 64)).toString("utf8").replace(/\0+$/, "");
const actions = [];
const view = new DataView(memory.buffer, actionPtr, actionCount * 2);
for (let i = 0; i < actionCount; i += 1) {
  actions.push(view.getInt16(i * 2, true));
}

console.log(JSON.stringify({
  plan_sha256: hash,
  best_cost: Number(api.jepa_best_cost()),
  actions,
  deployed_bytes: api.jepa_model_bytes(),
}));
