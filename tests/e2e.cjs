// The browser and the standalone runner consume exactly the same bytes over loopback.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { createServer } = require("node:http");
const { once } = require("node:events");
const { readFile } = require("node:fs/promises");
const { join, extname } = require("node:path");
const { chromium } = require("playwright");

const ROOT = process.env.JEPA_WEB_ROOT || join(__dirname, "..", "web");
const load = name => readFile(join(ROOT, name));
const TYPES = {
  ".html": "text/html",
  ".css": "text/css",
  ".js": "text/javascript",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".jepa": "application/octet-stream",
};
const digest = value => createHash("sha256").update(value).digest("hex");
const ready = page => page.waitForFunction(() => window.jepaDemo?.ready);
const retry = page => page.waitForSelector("#retry:visible");
const text = (page, id) => page.locator(`#${id}`).textContent();

function traffic() {
  const Base = window.Worker;
  const proof = { pending: "", delayed: [], sent: [], timeout: false };
  window.proof = proof;
  const timeout = window.setTimeout;
  window.setTimeout = (fn, ms, ...rest) => timeout(fn, proof.timeout && ms === 30000 ? 1 : ms, ...rest);
  window.Worker = class extends Base {
    constructor(...args) {
      super(...args);
      if (!proof.worker || !window.jepaDemo?.ready) proof.worker = this;
      this.addEventListener("message", e => {
        if (proof.block === e.data.id) {
          e.stopImmediatePropagation();
          proof.delayed.push(e.data);
          proof.block = null;
        }
      });
    }
    postMessage(data) {
      proof.sent.push(data);
      if (data.type === proof.pending) {
        proof.block = data.id;
        proof.pending = "";
      }
      return super.postMessage(data);
    }
  };
}

async function checkPage(browser, url, tasks, expected) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", msg => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  page.on("request", r => {
    if (!r.url().startsWith(url)) errors.push("external request");
  });
  await page.addInitScript(traffic);
  await page.goto(url);
  await ready(page);
  assert.match(await text(page, "bytes"), /bytes$/);
  const bytes = (await load("model.jepa")).length;
  assert.equal(await text(page, "bytes"), `${bytes.toLocaleString("en-US")} bytes`);
  assert.equal(await text(page, "futures"), "9,000");
  // A width change must leave the height stable before the observer redraws the plot.
  assert.ok(
    await page.locator("#chart").evaluate(chart => {
      const height = chart.viewBox.baseVal.height;
      chart.style.width = "75%";
      const narrow = chart.clientHeight;
      chart.style.removeProperty("width");
      return height === narrow && height === chart.clientHeight;
    })
  );
  await page.locator("#run").press("Enter");
  await page.waitForFunction(() => /^[a-f0-9]{64}$/.test(document.querySelector("#hash").textContent));
  assert.equal(await text(page, "hash"), expected[0].hashes[0]);
  await page.waitForFunction(() => document.querySelector("#run").textContent === "Run again");
  assert.match(await text(page, "status"), expected[0].success ? /Goal reached in/ : /Not solved/);
  assert.equal(await text(page, "hash"), expected[0].hashes.at(-1));
  assert.equal(await text(page, "steps"), `${expected[0].steps} / 50`);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.locator("#run").press("Space");
  await page.waitForFunction(() => document.querySelector("#run").textContent === "Run again");
  assert.equal(await text(page, "hash"), expected[0].hashes.at(-1));
  await page.setViewportSize({ width: 320, height: 840 });
  await page.waitForFunction(() => {
    const label = document.querySelector("#chart text");
    return parseFloat(getComputedStyle(label).fontSize) * label.getScreenCTM().d >= 11.9;
  });
  await page.locator("summary").click();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const tick = page.locator("#chart text").filter({ hasText: /^25$/ });
  await tick.hover();
  assert.match(await text(page, "tip"), /^Step 25 ·/);
  await page.locator("summary").click();
  await page.setViewportSize({ width: 1280, height: 900 });
  const outcomes = await page.evaluate(n => window.jepaDemo.benchmark(n), expected.length);
  assert.deepEqual(
    outcomes,
    expected.map(({ success, hashes }, i) => ({ id: tasks[i].id, success, hashes }))
  );
  assert.match(await text(page, "status"), /6 of 6 completed tasks/);

  const full = expected.findIndex(x => x.steps === 50);
  if (full >= 0) {
    for (let i = 0; i < full; i++) await page.locator("#next").press("Enter");
    await page.locator("#run").press("Enter");
    await page.waitForFunction(() => document.querySelector("#run").textContent === "Run again");
    const table = await page
      .locator("#table tbody tr")
      .evaluateAll(rows => rows.map(row => Array.from(row.cells, cell => cell.textContent)));
    assert.equal(table.length, 11);
    assert.deepEqual(table[0], ["0", "100%", "—", "100%"]);
    assert.ok(table[5].slice(1).every(x => x !== "—"));
    assert.deepEqual(table[10].slice(0, 2), ["50", "—"]);
    assert.equal(await page.locator("#chart path").count(), 3);
    assert.equal(await page.locator("#chart .dot.actual").count(), 11);
    assert.equal(await page.locator("#chart .dot.imagined").count(), 12);
  }
  await page.reload();
  await ready(page);
  const box = await page.locator("#world").boundingBox();
  const at = (x, y) => [box.x + (x / 512) * box.width, box.y + (y / 512) * box.height];
  const [, , x, y] = tasks[0].goal;
  await page.mouse.move(...at(x, y));
  await page.mouse.down();
  await page.mouse.move(...at(x + 25, y + 15), { steps: 4 });
  await page.mouse.up();
  assert.match(await text(page, "task"), /Custom goal/);
  const arena = page.locator("#world");
  await arena.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Shift+ArrowUp");
  assert.match(await text(page, "status"), new RegExp(`${Math.round(x + 30)}, ${Math.round(y - 5)}`));
  await page.keyboard.press("Shift+ArrowDown");
  await page.keyboard.press("Shift+ArrowLeft");
  const original = await page.evaluate(() => window.jepaDemo.benchmark(1));
  assert.deepEqual(original, [outcomes[0]]);

  // Supersede an outstanding reset, plan and step. Release each stale reply afterwards.
  for (const type of ["reset", "plan", "step"]) {
    await page.evaluate(type => {
      window.proof.pending = type;
    }, type);
    await page.click("#run");
    await page.waitForFunction(() => window.proof.delayed.length);
    await page.click(type === "plan" ? "#next" : "#run");
    await page.evaluate(() => {
      const { worker, delayed } = window.proof;
      worker.dispatchEvent(new MessageEvent("message", { data: delayed.pop() }));
    });
    await page.waitForFunction(() => /^(Ready|Stopped)/.test(document.querySelector("#status").textContent));
    assert.equal(await text(page, "steps"), "0 / 50");
    assert.equal(await text(page, "hash"), "—");
    assert.equal(await page.locator("#table tbody tr").count(), 0);
    assert.equal(await page.locator("figure.empty").count(), 2);
  }

  await page.evaluate(() => {
    window.proof.pending = "runTask";
    window.batch = window.jepaDemo.benchmark(6);
  });
  await page.waitForFunction(() => window.proof.delayed.length);
  await page.locator("#next").press("Enter");
  assert.deepEqual(await page.evaluate(() => window.batch), []);
  assert.equal(await text(page, "bench"), "Benchmark");
  await page.click("#bench");
  await page.click("#bench");
  assert.equal(await text(page, "status"), "Benchmark cancelled.");

  const bad = await page.evaluate(async () => {
    const worker = new Worker("worker.js", { type: "module" });
    try {
      return await new Promise(resolve => {
        worker.onmessage = ({ data }) => resolve(data.error);
        worker.postMessage({ id: 1, generation: 0, type: "constructor", args: {} });
      });
    } finally {
      worker.terminate();
    }
  });
  assert.equal(bad.code, "E_INPUT");
  await page.evaluate(() => window.proof.worker.onerror(new Event("error")));
  await retry(page);
  assert.equal(await page.locator("#run").isDisabled(), true);
  await page.click("#retry");
  await ready(page);
  await page.evaluate(() => {
    window.proof.timeout = true;
    window.proof.pending = "reset";
  });
  await page.click("#run");
  await retry(page);
  await page.evaluate(() => {
    window.proof.timeout = false;
  });
  await page.locator("#retry").press("Enter");
  await ready(page);
  for (const width of [320, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      `overflow at ${width}`
    );
    await arena.focus();
    await page.keyboard.press("ArrowLeft");
    assert.ok(await arena.evaluate(el => parseFloat(getComputedStyle(el).outlineWidth) >= 2));
  }
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkEvidence(browser, url) {
  const page = await browser.newPage({ reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", msg => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  page.on("request", r => {
    if (!r.url().startsWith(url)) errors.push("external request");
  });
  await page.goto(url);
  await ready(page);
  await page.getByRole("link", { name: "Results", exact: true }).click();
  await page.waitForSelector("#report:visible");
  assert.equal(await text(page, "rate0"), "42.4%");
  assert.equal(await text(page, "rate1"), "68.8%");
  assert.match(await text(page, "intro"), /\+26\.5.*\+22\.7 to \+30\.2/);
  assert.equal(await page.locator("#demoChoice option").count(), 50);
  assert.equal(await page.locator("#demos svg").count(), 19);
  assert.equal(await page.locator("#rates tr").count(), 12);
  await page.selectOption("#demoChoice", "0");
  assert.equal(await text(page, "ok1"), "Miss");
  await page.locator("#play").press("Enter");
  await page.waitForFunction(() => +document.querySelector("#frame").value >= 1);
  await page.locator("#play").press("Space");
  await page.locator("#frame").press("Home");
  assert.equal(await text(page, "time"), "0 / 50");
  await page.selectOption("#demoChoice", "7");
  assert.equal(await text(page, "ok1"), "Hit at 25");
  assert.equal(await text(page, "ok0"), "Miss");
  await page.locator("#stressLink").click();
  assert.match(await text(page, "nobs"), /^190 tasks/);
  await page.selectOption("#contrast", "direct");
  assert.match(await text(page, "effect"), /-13\.2 percentage points/);
  await page.selectOption("#forecastGroup", "stress");
  assert.match(await text(page, "forecast"), /1\.207/);
  await page.selectOption("#forecastModel", "v1");
  assert.match(await text(page, "forecast"), /1\.382/);
  for (const [key, label, rate] of [
    ["move", "620", "57.5%"],
    ["near", "330", "90.2%"],
    ["all", "950", "68.8%"],
  ]) {
    const button = page.locator(`button[data-key=${key}]`);
    await button.press("Enter");
    assert.equal(await button.getAttribute("aria-pressed"), "true");
    assert.ok((await text(page, "nobs")).startsWith(`${label} tasks`));
    assert.ok((await page.locator("#rates .primary").textContent()).includes(rate));
  }
  for (const width of [1440, 845, 740, 390, 320]) {
    await page.setViewportSize({ width, height: 860 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  await page.getByRole("link", { name: "Planner", exact: true }).click();
  await ready(page);
  assert.deepEqual(errors, []);
  await page.close();
}

async function main() {
  const { Runtime, runTask } = await import("../web/runtime.js");
  const rt = await Runtime.load(await load("jepa_pusht.wasm"), await load("model.jepa"));
  const doc = JSON.parse(await load("tasks.json"));
  const tasks = doc.rows;
  const expected = [];
  try {
    const sim = rt.simulator();
    for (const task of tasks.slice(0, 6)) expected.push(runTask(rt, sim, task));
  } finally {
    rt.close();
  }
  assert.equal(expected.length, 6);
  let fault = "";
  const server = createServer(async (req, res) => {
    const name = new URL(req.url, "http://127.0.0.1").pathname.slice(1) || "index.html";
    if (!/^[\w.-]+$/.test(name) || !TYPES[extname(name)] || (fault === "missing" && name === "bundle.json"))
      return res.writeHead(404).end();
    try {
      let body = await load(name);
      let mime = TYPES[extname(name)];
      if (fault === "swap" && name === "model.jepa") body[0] ^= 1;
      if (fault === name && (name === "comparison.json" || name === "replays.json")) body[0] ^= 1;
      if (fault === "mime" && name === "jepa_pusht.wasm") mime = "text/plain";
      if (fault === "oversize" && name === "bundle.json") body = Buffer.alloc(65537);
      if (fault === "duplicateKey" && name === "bundle.json")
        body = Buffer.from(`{"schema":1,${body.toString().slice(1)}`);
      if (["duplicate", "shape", "zero", "unverified"].includes(fault)) {
        const first = structuredClone(tasks[0]);
        if (fault === "shape") first.start.pop();
        if (fault === "zero") first.goal = [...first.start];
        const raw = Buffer.from(
          JSON.stringify({ ...doc, rows: fault === "duplicate" ? [first, first] : [first] })
        );
        if (name === "tasks.json") body = raw;
        if (name === "bundle.json") {
          const meta = JSON.parse(body);
          meta.tasks = { ...meta.tasks, sha256: digest(raw), size: raw.length };
          meta.status = fault === "unverified" ? "released" : "candidate";
          meta.registry_sha256 = null;
          meta.gate_sha256 = null;
          body = Buffer.from(JSON.stringify(meta));
        }
      }
      res
        .writeHead(200, {
          "content-type": mime,
          "content-length": body.length,
          "x-content-type-options": "nosniff",
          "content-security-policy": "frame-ancestors 'none'",
        })
        .end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  let browser;
  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const url = `http://127.0.0.1:${server.address().port}/`;
    browser = await chromium.launch();
    await checkPage(browser, url, tasks, expected);
    await checkEvidence(browser, url);
    const page = await browser.newPage({ reducedMotion: "reduce" });
    for (const asset of ["comparison.json", "replays.json"]) {
      fault = asset;
      await page.goto(`${url}evidence.html`);
      await page.waitForFunction(() =>
        document.querySelector("#loading").textContent.includes("Could not verify")
      );
      assert.ok(await page.locator("#report").isHidden());
    }
    console.log("Verified paired results, filters, replay, mobile widths and corrupt evidence handling.");
    for (const failure of [
      "missing",
      "swap",
      "mime",
      "oversize",
      "duplicateKey",
      "duplicate",
      "shape",
      "unverified",
    ]) {
      fault = failure;
      await page.goto(url);
      await retry(page);
      assert.ok(await page.locator("#run").isDisabled(), failure);
      assert.match(await text(page, "status"), /retry/i);
    }
    fault = "zero";
    await page.click("#retry");
    await ready(page);
    await page.click("#run");
    await page.waitForFunction(() => document.querySelector("#run").textContent === "Run again");
    assert.match(await text(page, "units"), /Raw latent units/);
    assert.match(await page.locator("#table tbody").textContent(), /0 u/);
    assert.doesNotMatch(await page.locator("#table tbody").textContent(), /NaN|Infinity|%/);
    console.log(
      "Matched six full task outcomes and every plan hash. Verified recovery, cancellation, keyboard and chart."
    );
  } finally {
    try {
      await browser?.close();
    } finally {
      server.closeAllConnections();
      server.close();
    }
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
