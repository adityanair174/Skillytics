// Cloudflare Pages answers a byte-range request with the whole file (200). Video players seek with
// ranges, and Safari won't play a video at all without them, so ranges of the replay footage are
// cut here from the full file. The asset server may not say how long a file is: then the first
// range request for it reads it to the end once, and its size is kept (per ETag) so later ones
// stream straight through.

export type Span = { start: number; end: number };

const knownSizes = new Map<string, number>();

/** The single byte range asked for; null means answer with the whole file (allowed for anything odd). */
export function parseRange(header: string, size: number): Span | null | "unsatisfiable" {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!match || (match[1] === "" && match[2] === "")) return null;
  if (match[1] === "") {
    const suffix = Number(match[2]);
    return suffix === 0 ? "unsatisfiable" : { start: Math.max(0, size - suffix), end: size - 1 };
  }
  const start = Number(match[1]);
  if (match[2] !== "" && Number(match[2]) < start) return null;
  if (start >= size) return "unsatisfiable";
  return { start, end: match[2] === "" ? size - 1 : Math.min(Number(match[2]), size - 1) };
}

/** Adds range support to a full 200 response for video or audio; anything else passes through untouched. */
export async function withRanges(request: Request, response: Response, sizes = knownSizes): Promise<Response> {
  const type = response.headers.get("Content-Type") ?? "";
  const media = type.startsWith("video/") || type.startsWith("audio/");
  if (!media || request.method !== "GET" || response.status !== 200 || !response.body || response.headers.has("Content-Encoding")) {
    return response;
  }
  const headers = new Headers(response.headers);
  headers.set("Accept-Ranges", "bytes");
  const range = request.headers.get("Range");
  const etag = response.headers.get("ETag");
  const ifRange = request.headers.get("If-Range");
  if (!range || !etag || (ifRange !== null && ifRange !== etag)) return new Response(response.body, { status: 200, headers });

  let body: ReadableStream<Uint8Array> = response.body;
  let size = sizes.get(etag) ?? Number(response.headers.get("Content-Length") ?? Number.NaN);
  if (!Number.isSafeInteger(size)) {
    const chunks = await readAll(body);
    size = chunks.reduce((total, chunk) => total + chunk.byteLength, 0);
    sizes.set(etag, size);
    body = streamOf(chunks);
  }

  const span = parseRange(range, size);
  if (span === null) {
    headers.set("Content-Length", String(size));
    return new Response(fixedLength(body, size), { status: 200, headers });
  }
  if (span === "unsatisfiable") {
    await body.cancel();
    headers.delete("Content-Length");
    headers.set("Content-Range", `bytes */${size}`);
    return new Response(null, { status: 416, headers });
  }
  const length = span.end - span.start + 1;
  headers.set("Content-Range", `bytes ${span.start}-${span.end}/${size}`);
  headers.set("Content-Length", String(length));
  const part = span.start === 0 && span.end === size - 1 ? body : slice(body, span);
  return new Response(fixedLength(part, length), { status: 206, headers });
}

// Cloudflare hands asset bodies over in small chunks (about 4 KB, so ~6,000 for a 24 MB clip), and
// every chunk handled here costs CPU time, which the free plan caps at 10 ms a request. Its BYOB
// readers can fill a whole block at once (readAtLeast), so there they're read 1 MiB at a time.
const BLOCK = 1 << 20;

type ReadAtLeast = (min: number, view: Uint8Array) => Promise<ReadableStreamReadResult<Uint8Array>>;

export interface BlockReader {
  /** The next block, or null at the end. */
  read(): Promise<Uint8Array | null>;
  cancel(reason?: unknown): Promise<void>;
}

export function blockReader(body: ReadableStream<Uint8Array>): BlockReader {
  let byob: (ReadableStreamBYOBReader & { readAtLeast?: ReadAtLeast }) | null = null;
  try {
    byob = body.getReader({ mode: "byob" });
  } catch {
    // Not a byte stream: read it chunk by chunk.
  }
  const readAtLeast = byob?.readAtLeast?.bind(byob);
  if (byob && readAtLeast) {
    const reader = byob;
    let ended = false;
    return {
      async read() {
        while (!ended) {
          const { done, value } = await readAtLeast(BLOCK, new Uint8Array(BLOCK));
          ended = done;
          if (value && value.byteLength > 0) return value;
        }
        return null;
      },
      cancel: (reason) => reader.cancel(reason),
    };
  }
  byob?.releaseLock();
  const reader = body.getReader();
  return {
    async read() {
      const { done, value } = await reader.read();
      return done ? null : value;
    },
    cancel: (reason) => reader.cancel(reason),
  };
}

async function readAll(body: ReadableStream<Uint8Array>): Promise<Uint8Array[]> {
  const chunks: Uint8Array[] = [];
  const reader = blockReader(body);
  for (let block = await reader.read(); block; block = await reader.read()) chunks.push(block);
  return chunks;
}

function streamOf(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  let next = 0;
  return new ReadableStream({
    pull(controller) {
      if (next < chunks.length) controller.enqueue(chunks[next++]);
      else controller.close();
    },
  });
}

/** Bytes start..end (inclusive) of a stream, reading no further than needed. */
export function slice(body: ReadableStream<Uint8Array>, { start, end }: Span): ReadableStream<Uint8Array> {
  const reader = blockReader(body);
  let offset = 0;
  return new ReadableStream({
    async pull(controller) {
      for (;;) {
        const block = await reader.read();
        if (!block) return controller.close();
        const from = offset;
        offset += block.byteLength;
        if (offset <= start) continue;
        controller.enqueue(block.subarray(Math.max(0, start - from), Math.min(block.byteLength, end + 1 - from)));
        if (offset > end) {
          controller.close();
          await reader.cancel();
        }
        return;
      }
    },
    cancel: (reason) => reader.cancel(reason),
  });
}

// On Cloudflare a streamed body is sent chunked unless it goes through a FixedLengthStream, and
// players want a Content-Length on their ranges. Elsewhere (tests) the stream is used as it is.
type FixedLengthStreamClass = new (length: number) => TransformStream<Uint8Array, Uint8Array>;
function fixedLength(body: ReadableStream<Uint8Array>, length: number): ReadableStream<Uint8Array> {
  const Fixed = (globalThis as { FixedLengthStream?: FixedLengthStreamClass }).FixedLengthStream;
  return Fixed ? body.pipeThrough(new Fixed(length)) : body;
}
