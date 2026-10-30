import { FILM_FPS, FILM_W } from "./film";
import { Mp4Writer } from "./mp4";

// Turning the film's frames into a video file. Where the browser has a video encoder
// (WebCodecs), every frame is drawn and encoded as fast as the device allows and written
// as an MP4. Elsewhere the film is recorded as it plays, in real time.

export type DrawFrame = (ctx: CanvasRenderingContext2D, t: number) => void;

export interface EncodedFilm {
  blob: Blob;
  ext: "mp4" | "webm";
}

// H.264 Baseline (no B-frames, so decode order is display order), full HD first.
const CONFIGS = [
  { codec: "avc1.424028", width: 1080, height: 1920, bitrate: 3_200_000 },
  { codec: "avc1.420028", width: 1080, height: 1920, bitrate: 3_200_000 },
  { codec: "avc1.42001f", width: 720, height: 1280, bitrate: 2_000_000 },
];

const breathe = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
const cancelled = () => new DOMException("The film was cancelled", "AbortError");

function bytesOf(source: AllowSharedBufferSource): Uint8Array {
  return source instanceof ArrayBuffer || source instanceof SharedArrayBuffer
    ? new Uint8Array(source.slice(0))
    : new Uint8Array(source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength));
}

export async function encodeFilm(draw: DrawFrame, duration: number, onProgress: (share: number) => void, signal?: AbortSignal): Promise<EncodedFilm> {
  if (typeof VideoEncoder !== "undefined" && typeof VideoFrame !== "undefined") {
    const mp4 = await encodeMp4(draw, duration, onProgress, signal);
    if (mp4) return mp4;
  }
  return recordRealtime(draw, duration, onProgress, signal);
}

async function encodeMp4(draw: DrawFrame, duration: number, onProgress: (share: number) => void, signal?: AbortSignal): Promise<EncodedFilm | null> {
  let chosen: VideoEncoderConfig | null = null;
  for (const c of CONFIGS) {
    const config: VideoEncoderConfig = { ...c, framerate: FILM_FPS, avc: { format: "avc" }, latencyMode: "quality" };
    const support = await VideoEncoder.isConfigSupported(config).catch(() => null);
    if (support?.supported) {
      chosen = config;
      break;
    }
  }
  if (!chosen) return null;

  const canvas = document.createElement("canvas");
  canvas.width = chosen.width;
  canvas.height = chosen.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const writer = new Mp4Writer({ width: chosen.width, height: chosen.height, fps: FILM_FPS });
  let failure: unknown = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      const description = meta?.decoderConfig?.description;
      try {
        writer.add(data, chunk.type === "key", description ? bytesOf(description) : undefined);
      } catch (e) {
        failure = e;
      }
    },
    error: (e) => {
      failure = e;
    },
  });
  encoder.configure(chosen);
  const frames = Math.round(duration * FILM_FPS);
  const scale = chosen.width / FILM_W;
  try {
    for (let i = 0; i < frames; i++) {
      if (signal?.aborted) throw cancelled();
      if (failure) throw failure;
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      draw(ctx, i / FILM_FPS);
      const frame = new VideoFrame(canvas, { timestamp: Math.round((i * 1e6) / FILM_FPS), duration: Math.round(1e6 / FILM_FPS) });
      encoder.encode(frame, { keyFrame: i % (FILM_FPS * 2) === 0 });
      frame.close();
      while (encoder.encodeQueueSize > 6) await breathe();
      if (i % 6 === 0) {
        onProgress(i / frames);
        await breathe();
      }
    }
    await encoder.flush();
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
  if (failure) throw failure;
  onProgress(1);
  return { blob: new Blob([writer.finish() as BlobPart], { type: "video/mp4" }), ext: "mp4" };
}

async function recordRealtime(draw: DrawFrame, duration: number, onProgress: (share: number) => void, signal?: AbortSignal): Promise<EncodedFilm> {
  const canvas = document.createElement("canvas");
  canvas.width = 720;
  canvas.height = 1280;
  const ctx = canvas.getContext("2d");
  if (!ctx || typeof MediaRecorder === "undefined" || !canvas.captureStream) throw new Error("This browser can't make videos. Try Chrome or Safari.");
  const scale = canvas.width / FILM_W;
  const type = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t)) ?? "video/webm";
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  draw(ctx, 0);
  const stream = canvas.captureStream(FILM_FPS);
  const recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 2_500_000 });
  const parts: Blob[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data.size) parts.push(e.data);
  };
  const stopped = new Promise<void>((resolve) => {
    recorder.onstop = () => resolve();
  });
  recorder.start(500);
  const t0 = performance.now();
  await new Promise<void>((resolve) => {
    const tick = () => {
      const t = (performance.now() - t0) / 1000;
      if (signal?.aborted || t >= duration) {
        resolve();
        return;
      }
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      draw(ctx, t);
      onProgress(t / duration);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  recorder.stop();
  await stopped;
  for (const track of stream.getTracks()) track.stop();
  if (signal?.aborted) throw cancelled();
  onProgress(1);
  const mime = type.split(";")[0];
  return { blob: new Blob(parts, { type: mime }), ext: mime === "video/mp4" ? "mp4" : "webm" };
}
