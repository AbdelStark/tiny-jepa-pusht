// Requests are scoped to one generation. A superseded call always settles exactly once.

import { u32 } from "./assets.js";
import { problem } from "./runtime.js";

export class Session {
  #worker;
  #counter = 0;
  #pending = new Map();
  #failed;
  generation = 0;

  constructor(failed) {
    this.#failed = failed;
    const worker = new Worker("worker.js", { type: "module" });
    this.#worker = worker;
    worker.onerror = event => {
      event.preventDefault();
      this.close(problem("E_WORKER"));
    };
    worker.onmessageerror = () => this.close(problem("E_WORKER"));
    worker.onmessage = ({ data }) => {
      if (!data || !u32(data.id) || !u32(data.generation)) return this.close(problem("E_WORKER"));
      const item = this.#pending.get(data.id);
      if (!item || data.generation !== this.generation) return;
      if (Object.hasOwn(data, "error") || !Object.hasOwn(data, "result")) {
        const code = data.error?.code;
        this.close(problem(/^E_[A-Z_]{1,24}$/.test(code) ? code : "E_WORKER"));
        return;
      }
      clearTimeout(item.timer);
      this.#pending.delete(data.id);
      item.resolve(data.result);
    };
  }

  #reject(error) {
    for (const { reject, timer } of this.#pending.values()) {
      clearTimeout(timer);
      reject(error);
    }
    this.#pending.clear();
  }

  advance() {
    this.generation++;
    this.#reject(problem("E_CANCELLED"));
    return this.generation;
  }

  async call(generation, type, args = {}) {
    if (!this.#worker) throw problem("E_CLOSED");
    if (generation !== this.generation) throw problem("E_CANCELLED");
    const id = ++this.#counter;
    if (!u32(id) || !u32(generation)) {
      this.close(problem("E_LIMIT"));
      throw problem("E_LIMIT");
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.close(problem("E_WORKER")), 30000);
      this.#pending.set(id, { resolve, reject, timer });
      try {
        this.#worker.postMessage({ id, generation, type, args });
      } catch {
        this.close(problem("E_WORKER"));
      }
    });
  }

  close(error) {
    if (!this.#worker) return;
    this.generation++;
    this.#worker.terminate();
    this.#worker = null;
    this.#reject(error ?? problem("E_CLOSED"));
    if (error) this.#failed(error);
  }
}
