// Drives the real demo page: loads, runs one task to the end, drags the goal, and checks that
// Chromium produces the golden plan and reproduces the closed-loop outcomes measured in Node.
const assert = require("node:assert/strict");
const { createServer } = require("node:http");
const { readFile } = require("node:fs/promises");
const { extname, join, normalize } = require("node:path");
const { chromium } = require("playwright");

const ROOT = join(__dirname, "..", "web");
const TYPES = {
  ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
  ".json": "application/json", ".wasm": "application/wasm", ".jepa": "application/octet-stream",
};
const BENCHMARK_TASKS = 6;

async function main() {
  const { Runtime, runTask } = await import("../web/runtime.js");
  const load = (name) => readFile(join(ROOT, name));
  const rt = await Runtime.load(await load("jepa_pusht.wasm"), await load("model.jepa"));
  const tasks = JSON.parse(await load("tasks.json"));
  const sim = rt.simulator();
  const expected = tasks.slice(0, BENCHMARK_TASKS).map((t) => runTask(rt, sim, t));

  const server = createServer(async (request, response) => {
    const path = normalize(new URL(request.url, "http://x").pathname);
    try {
      const body = await readFile(join(ROOT, path === "/" ? "index.html" : path));
      response.writeHead(200, { "content-type": TYPES[extname(path)] ?? "text/html" }).end(body);
    } catch {
      response.writeHead(404).end();
    }
  }).listen(0);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    await page.goto(`http://localhost:${server.address().port}/`);
    await page.waitForFunction(() => window.jepaDemo?.ready);
    const status = () => page.textContent("#status");

    await page.click("#run");
    await page.waitForFunction(() => /^[0-9a-f]{64}$/.test(document.querySelector("#hash").textContent));
    assert.equal(await page.textContent("#hash"), expected[0].hashes[0], "first plan");
    await page.waitForFunction(() => document.querySelector("#run").textContent === "Run again");
    assert.match(await status(), expected[0].success ? /Goal reached in/ : /Not solved/);

    const outcomes = await page.evaluate((n) => window.jepaDemo.benchmark(n), BENCHMARK_TASKS);
    assert.deepEqual(
      outcomes.map(({ success, hashes }) => ({ success, hashes })),
      expected.map(({ success, hashes }) => ({ success, hashes })),
      "browser and Node must agree on every plan",
    );

    const box = await page.locator("#world").boundingBox();
    const at = (x, y) => [box.x + (x / 512) * box.width, box.y + (y / 512) * box.height];
    const [, , x, y] = tasks[0].goal;
    await page.mouse.move(...at(x, y));
    await page.mouse.down();
    await page.mouse.move(...at(x + 25, y + 15), { steps: 4 });
    await page.mouse.up();
    await page.waitForFunction(() => /Custom goal/.test(document.querySelector("#status").textContent));

    assert.deepEqual(errors, []);
    const solved = outcomes.filter((o) => o.success).length;
    console.log(`page OK; ${outcomes.length} tasks agree with Node, ${solved} solved`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
