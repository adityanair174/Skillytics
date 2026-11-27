// `npm run dev` with a local app store: the folder that
//   python -m product_pipeline.app_publish publish --store dir:<folder> ...
// writes, with the same layout as the R2 bucket (catalog/, matches/). The dev server answers
// /api/matches and /store/... from it with the code that runs on Cloudflare (edge/store.ts), so a match
// published here shows up in the app the way a match the cloud published shows up on app.skillytics.pro.
// The folder is player-app/.store (gitignored: it holds frames and footage of real players), or
// SKILLYTICS_LOCAL_STORE. Dev server only; no sign-in here, as with the rest of `npm run dev`.
// It also answers /api/progress (edge/progress.ts) as one fixed dev player (or the x-dev-player header),
// keeping the file under <folder>/progress/, so two origins (localhost and 127.0.0.1) act as two phones.

import { createReadStream } from "node:fs";
import { mkdir, readFile, readdir, stat, unlink, writeFile } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import { dirname, join, relative, resolve, sep } from "node:path";
import { Readable } from "node:stream";
import type { Plugin } from "vite";
import { type ProgressBucket, progressHandler } from "../edge/progress";
import { type Catalog, type MatchBucket, matchesHandler, storeHandler } from "../edge/store";

/** The store's bucket calls, over a folder. */
export function folderBucket(root: string): MatchBucket {
  const pathOf = (key: string) => {
    const path = resolve(root, key);
    if (!path.startsWith(resolve(root) + sep)) throw new Error(`${key} is outside the store`);
    return path;
  };
  const info = async (key: string) => {
    try {
      const s = await stat(pathOf(key));
      return s.isFile() ? { size: s.size, httpEtag: `"${s.size}-${Math.round(s.mtimeMs)}"` } : null;
    } catch {
      return null;
    }
  };
  return {
    head: info,
    async get(key, options) {
      const found = await info(key);
      if (!found) return null;
      const range = options?.range;
      const stream = createReadStream(pathOf(key), range ? { start: range.offset, end: range.offset + range.length - 1 } : {});
      return {
        ...found,
        body: Readable.toWeb(stream) as unknown as ReadableStream<Uint8Array>,
        text: async () => readFile(pathOf(key), "utf-8"),
      };
    },
    async list({ prefix }) {
      const walk = async (dir: string): Promise<string[]> => {
        const entries = await readdir(dir, { withFileTypes: true }).catch(() => []);
        const nested = await Promise.all(entries.map((e) => (e.isDirectory() ? walk(join(dir, e.name)) : [join(dir, e.name)])));
        return nested.flat();
      };
      const keys = (await walk(resolve(root))).map((p) => relative(resolve(root), p).split(sep).join("/"));
      return { objects: keys.filter((k) => k.startsWith(prefix)).sort().map((key) => ({ key })), truncated: false };
    },
  };
}

/** Progress files over a folder: the dev server's stand-in for the player-tags bucket. */
function progressBucket(root: string): ProgressBucket {
  const pathOf = (key: string) => {
    const path = resolve(root, key);
    if (!path.startsWith(resolve(root) + sep)) throw new Error(`${key} is outside the store`);
    return path;
  };
  return {
    async get(key) {
      try {
        const text = await readFile(pathOf(key), "utf-8");
        return { text: async () => text };
      } catch {
        return null;
      }
    },
    async put(key, value) {
      await mkdir(dirname(pathOf(key)), { recursive: true });
      await writeFile(pathOf(key), value);
    },
    async delete(key) {
      await unlink(pathOf(key)).catch(() => undefined);
    },
  };
}

function bodyOf(req: IncomingMessage): Promise<Buffer> {
  return new Promise((done, fail) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => done(Buffer.concat(chunks)));
    req.on("error", fail);
  });
}

async function send(res: ServerResponse, response: Response): Promise<void> {
  res.statusCode = response.status;
  response.headers.forEach((value, name) => res.setHeader(name, value));
  if (!response.body) return void res.end();
  Readable.fromWeb(response.body as never).pipe(res);
}

export function localStore(root = process.env.SKILLYTICS_LOCAL_STORE ?? resolve(__dirname, "../.store")): Plugin {
  return {
    name: "skillytics-local-store",
    apply: "serve",
    configureServer(server) {
      const env = { MATCHES: folderBucket(root) };
      const store = storeHandler();
      const progress = progressHandler(undefined, undefined, async (request) => ({ ok: true, email: request.headers.get("x-dev-player") ?? "dev-player@localhost" }));
      const progressEnv = { TAGS: progressBucket(root), TAGS_SALT: "dev" };
      server.middlewares.use((req: IncomingMessage, res: ServerResponse, next: () => void) => {
        const url = new URL(req.url ?? "/", "http://localhost");
        const request = () =>
          new Request(url, { method: req.method, headers: Object.entries(req.headers).flatMap(([k, v]): [string, string][] => (typeof v === "string" ? [[k, v]] : [])) });
        if (url.pathname === "/api/matches") {
          void readFile(resolve(__dirname, "../src/data/matches.json"), "utf-8")
            .then((text) => matchesHandler(JSON.parse(text) as Catalog)(request(), env))
            .then((response) => send(res, response), next);
          return;
        }
        if (url.pathname === "/api/progress") {
          void bodyOf(req)
            .then((body) =>
              progress(
                new Request(url, {
                  method: req.method,
                  headers: Object.entries(req.headers).flatMap(([k, v]): [string, string][] => (typeof v === "string" ? [[k, v]] : [])),
                  body: body.length && req.method !== "GET" && req.method !== "HEAD" ? body.toString("utf-8") : undefined,
                }),
                progressEnv,
              ),
            )
            .then((response) => send(res, response), next);
          return;
        }
        if (url.pathname.startsWith("/store/")) {
          void store(request(), env, decodeURIComponent(url.pathname.slice("/store/".length))).then((response) => send(res, response), next);
          return;
        }
        next();
      });
    },
  };
}
