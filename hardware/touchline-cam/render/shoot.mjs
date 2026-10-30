// Render views of the Touchline Cam in headless Chromium (three.js, render.html).
//
//   python3 export_scene.py            # once per CAD change
//   node shoot.mjs ../renders hero rear front section exploded pole
//   node shoot.mjs /tmp/maps "print:bench@el=-40&az=250"   # overhang map of one printed part
//
// A view is `name` or `name@query` (az, el, w, h, theme=dark). Print maps colour every face of the
// part, in its print orientation, that faces down: red for flat ceilings, orange for >50° overhangs.
// PLAYWRIGHT_MODULE and CHROME_PATH point at a Playwright install and a Chromium binary if they are
// not in the usual places.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".stl": "model/stl" };
const [outdir, ...views] = process.argv.slice(2);
if (!outdir || !views.length) {
  console.error("usage: node shoot.mjs <outdir> <view>[@query] ...");
  process.exit(2);
}

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^([.][.][/\\])+/, "");
  try {
    const body = await readFile(join(ROOT, path));
    res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(body);
  } catch {
    res.writeHead(404).end();
  }
}).listen(0, "127.0.0.1");
await new Promise((ok) => server.once("listening", ok));
const base = `http://127.0.0.1:${server.address().port}/render/render.html`;

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || undefined,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage();
page.on("pageerror", (error) => console.log("page error:", error.message));
try {
  for (const spec of views) {
    const [view, extra = ""] = spec.split("@");
    const query = new URLSearchParams(extra);
    await page.setViewportSize({ width: Number(query.get("w") || 1400), height: Number(query.get("h") || 1100) });
    await page.goto(`${base}?view=${encodeURIComponent(view)}&${extra}`);
    await page.waitForFunction(() => window.__done === true, null, { timeout: 180000 });
    const stats = await page.evaluate(() => window.__stats || null);
    const file = join(outdir, `${view.replace(":", "_")}${extra ? "_" + extra.replace(/[=&]/g, "") : ""}.png`);
    await page.screenshot({ path: file });
    console.log(file, stats ? JSON.stringify(stats) : "");
  }
} finally {
  await browser.close();
  server.close();
}
