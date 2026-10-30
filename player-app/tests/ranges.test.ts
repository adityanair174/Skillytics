import { afterEach, describe, expect, it } from "vitest";
import { blockReader, parseRange, slice, withRanges } from "../edge/ranges";

const SIZE = 10_000;
const file = Uint8Array.from({ length: SIZE }, (_, i) => i % 251);

/** The file as the asset server streams it: in 1000-byte chunks, with or without its length. */
function asset({ type = "video/mp4", length = true, etag = '"clip-v1"', encoding }: { type?: string; length?: boolean; etag?: string; encoding?: string } = {}) {
  let reads = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (reads * 1000 >= SIZE) return controller.close();
      controller.enqueue(file.slice(reads * 1000, (reads + 1) * 1000));
      reads += 1;
    },
  });
  const headers: Record<string, string> = { "Content-Type": type, ETag: etag };
  if (length) headers["Content-Length"] = String(SIZE);
  if (encoding) headers["Content-Encoding"] = encoding;
  return { response: new Response(body, { status: 200, headers }), chunksRead: () => reads };
}

const ask = (range?: string, extra: Record<string, string> = {}) =>
  new Request("https://app.skillytics.pro/data/game4/replay/left.mp4", { headers: { ...(range ? { Range: range } : {}), ...extra } });

const bytes = async (response: Response) => new Uint8Array(await response.arrayBuffer());

describe("reading the Range header", () => {
  it("understands the forms players send", () => {
    expect(parseRange("bytes=0-1", SIZE)).toEqual({ start: 0, end: 1 });
    expect(parseRange("bytes=0-", SIZE)).toEqual({ start: 0, end: SIZE - 1 });
    expect(parseRange("bytes=9000-", SIZE)).toEqual({ start: 9000, end: SIZE - 1 });
    expect(parseRange("bytes=-500", SIZE)).toEqual({ start: SIZE - 500, end: SIZE - 1 });
    expect(parseRange("bytes=-50000", SIZE)).toEqual({ start: 0, end: SIZE - 1 });
    expect(parseRange("bytes=9500-20000", SIZE)).toEqual({ start: 9500, end: SIZE - 1 });
  });

  it("answers odd requests with the whole file and impossible ones with 416", () => {
    expect(parseRange("bytes=0-1,5-6", SIZE)).toBeNull();
    expect(parseRange("bytes=500-100", SIZE)).toBeNull();
    expect(parseRange("items=0-1", SIZE)).toBeNull();
    expect(parseRange("bytes=-", SIZE)).toBeNull();
    expect(parseRange(`bytes=${SIZE}-`, SIZE)).toBe("unsatisfiable");
    expect(parseRange("bytes=-0", SIZE)).toBe("unsatisfiable");
  });
});

describe("serving ranges of the footage", () => {
  it("cuts the asked-for bytes out of the full file", async () => {
    const response = await withRanges(ask("bytes=1500-4499"), asset().response, new Map());
    expect(response.status).toBe(206);
    expect(response.headers.get("Content-Range")).toBe(`bytes 1500-4499/${SIZE}`);
    expect(response.headers.get("Content-Length")).toBe("3000");
    expect(response.headers.get("Accept-Ranges")).toBe("bytes");
    expect(await bytes(response)).toEqual(file.slice(1500, 4500));
  });

  it("answers Safari's two-byte probe and an open-ended seek", async () => {
    const probe = await withRanges(ask("bytes=0-1"), asset().response, new Map());
    expect(probe.headers.get("Content-Range")).toBe(`bytes 0-1/${SIZE}`);
    expect(await bytes(probe)).toEqual(file.slice(0, 2));
    const seek = await withRanges(ask("bytes=7777-"), asset().response, new Map());
    expect(seek.headers.get("Content-Range")).toBe(`bytes 7777-${SIZE - 1}/${SIZE}`);
    expect(await bytes(seek)).toEqual(file.slice(7777));
  });

  it("stops reading the file once the range is sent", async () => {
    const source = asset();
    const response = await withRanges(ask("bytes=0-1"), source.response, new Map());
    await bytes(response);
    expect(source.chunksRead()).toBeLessThanOrEqual(2);
  });

  it("learns a file's size once when the server doesn't give it, then streams", async () => {
    const sizes = new Map<string, number>();
    const first = await withRanges(ask("bytes=100-199"), asset({ length: false }).response, sizes);
    expect(first.headers.get("Content-Range")).toBe(`bytes 100-199/${SIZE}`);
    expect(await bytes(first)).toEqual(file.slice(100, 200));
    expect(sizes.get('"clip-v1"')).toBe(SIZE);

    const source = asset({ length: false });
    const second = await withRanges(ask("bytes=0-9"), source.response, sizes);
    expect(await bytes(second)).toEqual(file.slice(0, 10));
    expect(source.chunksRead()).toBeLessThanOrEqual(2);
  });

  it("keeps sizes apart per version of the file", async () => {
    const sizes = new Map([['"clip-v0"', 3]]);
    const response = await withRanges(ask("bytes=9990-"), asset({ length: false }).response, sizes);
    expect(response.headers.get("Content-Range")).toBe(`bytes 9990-${SIZE - 1}/${SIZE}`);
  });

  it("says 416 for a range past the end", async () => {
    const response = await withRanges(ask(`bytes=${SIZE + 5}-`), asset().response, new Map());
    expect(response.status).toBe(416);
    expect(response.headers.get("Content-Range")).toBe(`bytes */${SIZE}`);
  });

  it("sends the whole file when there's no range, or the file changed since (If-Range)", async () => {
    const plain = await withRanges(ask(), asset().response, new Map());
    expect(plain.status).toBe(200);
    expect(plain.headers.get("Accept-Ranges")).toBe("bytes");
    expect(await bytes(plain)).toEqual(file);
    const stale = await withRanges(ask("bytes=0-1", { "If-Range": '"clip-v0"' }), asset().response, new Map());
    expect(stale.status).toBe(200);
    expect(await bytes(stale)).toEqual(file);
  });

  it("leaves everything that isn't video or audio alone", async () => {
    for (const source of [asset({ type: "application/json" }), asset({ type: "video/mp4", encoding: "gzip" })]) {
      const response = await withRanges(ask("bytes=0-1"), source.response, new Map());
      expect(response).toBe(source.response);
    }
  });
});

describe("slice", () => {
  it("is exact at chunk boundaries", async () => {
    for (const [start, end] of [[0, 999], [999, 1000], [1000, 1999], [9999, 9999]]) {
      expect(await bytes(new Response(slice(asset().response.body!, { start, end })))).toEqual(file.slice(start, end + 1));
    }
  });
});

// Cloudflare's bodies are byte streams whose BYOB readers have readAtLeast (fill at least n bytes).
// Node's have no readAtLeast, so the Cloudflare path is exercised with a stand-in for it.
const byteStream = () => {
  let sent = 0;
  return new ReadableStream({
    type: "bytes",
    pull(controller) {
      if (sent >= SIZE) {
        controller.close();
        controller.byobRequest?.respond(0); // a pending BYOB read only settles on this
        return;
      }
      controller.enqueue(file.slice(sent, sent + 1000));
      sent += 1000;
    },
  });
};

type BYOBReader = ReadableStreamBYOBReader & { readAtLeast?: (min: number, view: Uint8Array) => Promise<ReadableStreamReadResult<Uint8Array>> };
const prototype = ReadableStreamBYOBReader.prototype as BYOBReader;

function likeCloudflare() {
  prototype.readAtLeast = async function (this: ReadableStreamBYOBReader, min: number, view: Uint8Array) {
    const capacity = view.byteLength; // the view is detached by the first read
    let buffer = view.buffer as ArrayBuffer;
    let filled = 0;
    while (filled < min) {
      const { done, value } = await this.read(new Uint8Array(buffer, filled, capacity - filled));
      if (value) {
        buffer = value.buffer as ArrayBuffer;
        filled += value.byteLength;
      }
      if (done) return { done: true, value: new Uint8Array(buffer, 0, filled) } as ReadableStreamReadResult<Uint8Array>;
    }
    return { done: false, value: new Uint8Array(buffer, 0, filled) };
  };
}

describe("reading the asset body", () => {
  afterEach(() => {
    delete prototype.readAtLeast;
  });

  const blocks = async (body: ReadableStream<Uint8Array>) => {
    const reader = blockReader(body);
    const out: Uint8Array[] = [];
    for (let block = await reader.read(); block; block = await reader.read()) out.push(block);
    return out;
  };

  it("takes the whole clip in big blocks on Cloudflare, not 4 KB chunks", async () => {
    likeCloudflare();
    const read = await blocks(byteStream());
    expect(read).toHaveLength(1);
    expect(read[0]).toEqual(file);
  });

  it("falls back to chunk by chunk anywhere else", async () => {
    expect(await blocks(byteStream())).toHaveLength(10);
    expect(await blocks(asset().response.body!)).toHaveLength(10);
  });

  it("cuts the same ranges either way", async () => {
    likeCloudflare();
    for (const range of ["bytes=1500-4499", "bytes=7777-", "bytes=0-1"]) {
      const sized = new Response(byteStream(), { headers: { "Content-Type": "video/mp4", ETag: '"b"', "Content-Length": String(SIZE) } });
      const unsized = new Response(byteStream(), { headers: { "Content-Type": "video/mp4", ETag: '"b"' } });
      const expected = await bytes(await withRanges(ask(range), asset().response, new Map()));
      expect(await bytes(await withRanges(ask(range), sized, new Map()))).toEqual(expected);
      expect(await bytes(await withRanges(ask(range), unsized, new Map()))).toEqual(expected);
    }
  });
});
