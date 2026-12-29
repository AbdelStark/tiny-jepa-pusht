// Same-origin checks bind responses to one reviewed receipt. They do not authenticate the server.
import { problem, vector } from "./runtime.js";

const PAIRS = "9ed437309b949332c13a53d73d8b953bcb03e690f56afc5ca78ee22f367ba7f9";
const ALL_TASKS = "7ce070af74c2664f6e0af5208a756c188ca630c4de97cd4652fe711376361886";
const MAX_JSON = 65536;
const FILES = {
  module: ["jepa_pusht.wasm", 160 * 1024],
  model: ["model.jepa", 2 ** 21],
  tasks: ["tasks.json", MAX_JSON],
};

export const u32 = n => Number.isInteger(n) && n >= 0 && n < 2 ** 32;
export const hash = value => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
export const check = (ok, code = "E_SCHEMA") => {
  if (!ok) throw problem(code);
};

export function fields(obj, names) {
  check(obj && Object.getPrototypeOf(obj) === Object.prototype);
  const keys = names ? names.split(" ") : [];
  check(Object.keys(obj).length === keys.length && keys.every(k => Object.hasOwn(obj, k)));
}

function record(obj, kind, names) {
  if (Object.hasOwn(obj, "extensions")) {
    const ext = obj.extensions;
    check(
      ext &&
        Object.getPrototypeOf(ext) === Object.prototype &&
        Object.values(ext).every(x => x === null || typeof x !== "object")
    );
    names += " extensions";
  }
  fields(obj, `schema kind ${names}`);
  check(obj.schema === 1 && obj.kind === kind);
}

function decode(bytes) {
  try {
    check(!(bytes[0] === 239 && bytes[1] === 187 && bytes[2] === 191));
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    let count = 0;
    const value = JSON.parse(text, (_, v) => {
      if (typeof v === "number") check(Number.isFinite(v));
      if (v && typeof v === "object" && !Array.isArray(v)) count += Object.keys(v).length;
      return v;
    });
    // The parser collapses duplicate names, so compare to the number of source key tokens.
    const keys = text.match(/"(?:\\.|[^"\\])*"\s*:/g);
    check(keys?.length === count);
    return value;
  } catch {
    throw problem("E_SCHEMA");
  }
}

export function validateTask(task) {
  fields(task, "id start goal");
  check(u32(task.id));
  for (const pose of [task.start, task.goal]) {
    check(Array.isArray(pose));
    vector(pose, 7);
    check(pose[4] >= 0 && pose[4] < 2 * Math.PI);
  }
  return task;
}

export function validateBundle(meta) {
  record(meta, "bundle", "model module tasks status registry_sha256 gate_sha256 runtime_commit");
  check(["fixture", "candidate", "released"].includes(meta.status));
  check(typeof meta.runtime_commit === "string" && /^[0-9a-f]{40}$/.test(meta.runtime_commit));
  for (const [k, [name, max]] of Object.entries(FILES)) {
    const ref = meta[k];
    fields(ref, "path size sha256");
    check(ref.path === `web/${name}` && hash(ref.sha256));
    check(u32(ref.size) && ref.size > 0 && ref.size <= max, "E_LIMIT");
  }
  for (const id of [meta.registry_sha256, meta.gate_sha256]) {
    check(hash(id) || (meta.status !== "released" && id === null));
  }
  return meta;
}

async function download(name, max, expected) {
  const url = new URL(name, import.meta.url);
  const response = await fetch(url, {
    mode: "same-origin",
    credentials: "omit",
    redirect: "error",
    cache: "no-store",
    signal: AbortSignal.timeout(30000),
  });
  check(
    response.ok && response.body && (!response.url || new URL(response.url).origin === url.origin),
    "E_FETCH"
  );
  if (name.endsWith(".wasm")) {
    check(response.headers.get("Content-Type")?.split(";")[0].trim() === "application/wasm", "E_FORMAT");
  }
  const header = response.headers.get("Content-Length");
  check(!header || (/^\d+$/.test(header) && Number(header) <= max), "E_LIMIT");
  const reader = response.body.getReader();
  const out = new Uint8Array(max);
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      check(length + value.length <= max, "E_LIMIT");
      out.set(value, length);
      length += value.length;
    }
  } finally {
    await reader.cancel();
  }
  const raw = out.subarray(0, length);
  if (expected) {
    check(length === expected.size, "E_INTEGRITY");
    const sha = await crypto.subtle.digest("SHA-256", raw);
    const digest = Array.from(new Uint8Array(sha), x => x.toString(16).padStart(2, "0")).join("");
    check(digest === expected.sha256, "E_INTEGRITY");
  }
  return raw;
}

export async function evidence() {
  const [stats, traces] = await Promise.all([
    download("comparison.json", 29545, {
      size: 29545,
      sha256: "da710ea4f85aabc73e232ceae98c80be5d3091d849dce6dfe5d2f64ae66046a3",
    }),
    download("replays.json", 203493, {
      size: 203493,
      sha256: "91f5563778567c1c521e548958d6f27ee306418e834b64754d6bda5ad94f5669",
    }),
  ]);
  const db = decode(stats);
  const replays = decode(traces);
  record(db, "motion_comparison", "v1 primary reserve stress forecasts");
  record(replays, "demo_replays", "rows");
  return { ...db, traces: replays.rows };
}

export async function assets(full) {
  const meta = validateBundle(decode(await download("bundle.json", MAX_JSON)));
  const get = k => download(FILES[k][0], FILES[k][1], meta[k]);
  const tasks = decode(await get("tasks"));
  record(tasks, "demo_tasks", "pairs_sha256 selection_seed rows");
  check(tasks.pairs_sha256 === PAIRS && tasks.selection_seed === 0);
  const { rows } = tasks;
  check(Array.isArray(rows) && rows.length > 0 && rows.length <= 50);
  check(new Set(rows.map(t => validateTask(t).id)).size === rows.length);
  check(meta.status !== "released" || rows.length === 50);
  check(rows.length !== 50 || meta.tasks.sha256 === ALL_TASKS, "E_INTEGRITY");
  if (!full) return { meta, rows };
  const [wasm, model] = await Promise.all([get("module"), get("model")]);
  return { meta, rows, wasm, model };
}
