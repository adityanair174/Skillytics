import { describe, expect, it } from "vitest";
import { Mp4Writer } from "../src/lib/mp4";

interface Box {
  type: string;
  start: number;
  size: number;
  body: number;
}

const u32 = (b: Uint8Array, at: number) => ((b[at] << 24) >>> 0) + (b[at + 1] << 16) + (b[at + 2] << 8) + b[at + 3];
const CONTAINERS = new Set(["moov", "trak", "mdia", "minf", "dinf", "stbl"]);

/** Every box in the file, depth first, so the test can check the layout a player reads. */
function boxes(b: Uint8Array, from = 0, to = b.length, out: Box[] = []): Box[] {
  let at = from;
  while (at < to) {
    const size = u32(b, at);
    const type = String.fromCharCode(b[at + 4], b[at + 5], b[at + 6], b[at + 7]);
    expect(size).toBeGreaterThanOrEqual(8);
    expect(at + size).toBeLessThanOrEqual(to);
    out.push({ type, start: at, size, body: at + 8 });
    if (CONTAINERS.has(type)) boxes(b, at + 8, at + size, out);
    at += size;
  }
  return out;
}

const AVCC = Uint8Array.from([1, 0x42, 0xc0, 0x28, 0xff, 0xe1, 0, 4, 0x67, 0x42, 0xc0, 0x28, 1, 0, 2, 0x68, 0xce]);

function film(frames: number, keyEvery: number) {
  const w = new Mp4Writer({ width: 1080, height: 1920, fps: 30 });
  for (let i = 0; i < frames; i++) w.add(new Uint8Array(10 + i).fill(i % 251), i % keyEvery === 0, i === 0 ? AVCC : undefined);
  return w.finish();
}

describe("the MP4 a match film is saved as", () => {
  it("puts the index before the data, so it can play while it downloads", () => {
    const types = boxes(film(3, 2)).map((b) => b.type);
    expect(types.filter((t) => ["ftyp", "moov", "mdat"].includes(t))).toEqual(["ftyp", "moov", "mdat"]);
    expect(types).toEqual(expect.arrayContaining(["mvhd", "trak", "tkhd", "mdia", "mdhd", "hdlr", "minf", "vmhd", "dinf", "stbl", "stsd", "stts", "stss", "stsc", "stsz", "stco"]));
  });

  it("indexes every frame where it really is", () => {
    const bytes = film(5, 2);
    const all = boxes(bytes);
    const at = (type: string) => all.find((b) => b.type === type)!;
    // stsz: version/flags, sample_size 0, count, then one size per frame
    const stsz = at("stsz").body;
    expect(u32(bytes, stsz + 8)).toBe(5);
    const sizes = [0, 1, 2, 3, 4].map((i) => u32(bytes, stsz + 12 + 4 * i));
    expect(sizes).toEqual([10, 11, 12, 13, 14]);
    // keyframes 1, 3, 5 (1-based)
    const stss = at("stss").body;
    expect(u32(bytes, stss + 4)).toBe(3);
    expect([0, 1, 2].map((i) => u32(bytes, stss + 8 + 4 * i))).toEqual([1, 3, 5]);
    // the one chunk offset lands on the first frame's bytes, right after the mdat header
    const offset = u32(bytes, at("stco").body + 8);
    expect(offset).toBe(at("mdat").start + 8);
    expect(bytes[offset + 10]).toBe(1); // frame 1 starts after frame 0's 10 bytes
  });

  it("says how long it is and how big", () => {
    const bytes = film(60, 30);
    const all = boxes(bytes);
    const mvhd = all.find((b) => b.type === "mvhd")!.body;
    expect(u32(bytes, mvhd + 12)).toBe(1000); // ms
    expect(u32(bytes, mvhd + 16)).toBe(2000); // 60 frames at 30 fps
    const tkhd = all.find((b) => b.type === "tkhd")!;
    expect(u32(bytes, tkhd.start + tkhd.size - 8) / 0x10000).toBe(1080);
    expect(u32(bytes, tkhd.start + tkhd.size - 4) / 0x10000).toBe(1920);
    const avcC = bytes.indexOf(0x61, all.find((b) => b.type === "stsd")!.body); // the avcC record rides inside avc1
    expect(avcC).toBeGreaterThan(0);
  });

  it("refuses a film that doesn't start on a keyframe or never described its stream", () => {
    const w = new Mp4Writer({ width: 720, height: 1280, fps: 30 });
    expect(() => w.add(new Uint8Array(4), false)).toThrow();
    const blind = new Mp4Writer({ width: 720, height: 1280, fps: 30 });
    blind.add(new Uint8Array(4), true);
    expect(() => blind.finish()).toThrow();
  });
});
