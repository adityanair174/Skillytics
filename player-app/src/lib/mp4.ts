// A minimal MP4 writer for one H.264 video track, so a match film saves as a file that
// WhatsApp, Instagram and the phone's gallery all accept (a WebM often isn't). It takes
// the browser encoder's output as-is: AVCC chunks plus the avcC record WebCodecs hands
// over as `decoderConfig.description`. Constant frame rate, no B-frames (Baseline
// profile), every sample in one chunk, and the index (moov) ahead of the data so the
// video can start playing before it has fully downloaded.

export interface Mp4Options {
  width: number;
  height: number;
  fps: number;
}

const TIMESCALE = 1000; // per frame the media clock moves `TIMESCALE`, at `fps * TIMESCALE` ticks a second

class Bytes {
  private parts: number[] = [];
  u8(v: number) {
    this.parts.push(v & 0xff);
    return this;
  }
  u16(v: number) {
    return this.u8(v >> 8).u8(v);
  }
  u32(v: number) {
    return this.u16(Math.floor(v / 0x10000) & 0xffff).u16(v & 0xffff);
  }
  str(s: string) {
    for (const c of s) this.u8(c.charCodeAt(0));
    return this;
  }
  zeros(n: number) {
    for (let i = 0; i < n; i++) this.u8(0);
    return this;
  }
  raw(b: Uint8Array) {
    for (const v of b) this.parts.push(v);
    return this;
  }
  done(): Uint8Array {
    return Uint8Array.from(this.parts);
  }
}

function box(type: string, ...children: Uint8Array[]): Uint8Array {
  const size = 8 + children.reduce((n, c) => n + c.length, 0);
  const out = new Uint8Array(size);
  new Bytes().u32(size).str(type).done().forEach((v, i) => (out[i] = v));
  let at = 8;
  for (const c of children) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

const fullBox = (type: string, version: number, flags: number, body: Uint8Array) => box(type, new Bytes().u8(version).u8(flags >> 16).u16(flags & 0xffff).done(), body);

const MATRIX = [0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000];

export class Mp4Writer {
  private sizes: number[] = [];
  private keys: number[] = [];
  private data: Uint8Array[] = [];
  private description: Uint8Array | null = null;

  constructor(private readonly o: Mp4Options) {}

  /** One encoded frame, in decode order. The first one must be a keyframe with its avcC record. */
  add(sample: Uint8Array, keyframe: boolean, description?: Uint8Array): void {
    if (description && !this.description) this.description = description;
    if (this.sizes.length === 0 && !keyframe) throw new Error("the first frame must be a keyframe");
    this.sizes.push(sample.length);
    if (keyframe) this.keys.push(this.sizes.length);
    this.data.push(sample);
  }

  get frames(): number {
    return this.sizes.length;
  }

  finish(): Uint8Array {
    if (!this.description) throw new Error("no avcC record: the encoder didn't describe the stream");
    if (!this.sizes.length) throw new Error("no frames");
    const ftyp = box("ftyp", new Bytes().str("isom").u32(0x200).str("isom").str("iso2").str("avc1").str("mp41").done());
    const mdatSize = 8 + this.sizes.reduce((a, b) => a + b, 0);
    // The moov's size doesn't depend on the offset it carries, so build it once to measure.
    const measure = this.moov(0);
    const moov = this.moov(ftyp.length + measure.length + 8);
    const out = new Uint8Array(ftyp.length + moov.length + mdatSize);
    out.set(ftyp, 0);
    out.set(moov, ftyp.length);
    let at = ftyp.length + moov.length;
    out.set(new Bytes().u32(mdatSize).str("mdat").done(), at);
    at += 8;
    for (const d of this.data) {
      out.set(d, at);
      at += d.length;
    }
    return out;
  }

  private moov(dataOffset: number): Uint8Array {
    const { width, height, fps } = this.o;
    const n = this.sizes.length;
    const mediaScale = fps * TIMESCALE;
    const mediaDuration = n * TIMESCALE;
    const movieDuration = Math.round((n / fps) * 1000);
    const matrix = (b: Bytes) => MATRIX.forEach((v) => b.u32(v));

    const mvhd = new Bytes().u32(0).u32(0).u32(1000).u32(movieDuration).u32(0x00010000).u16(0x0100).zeros(10);
    matrix(mvhd);
    mvhd.zeros(24).u32(2);

    const tkhd = new Bytes().u32(0).u32(0).u32(1).u32(0).u32(movieDuration).zeros(8).u16(0).u16(0).u16(0).u16(0);
    matrix(tkhd);
    tkhd.u32(width * 0x10000).u32(height * 0x10000);

    const mdhd = new Bytes().u32(0).u32(0).u32(mediaScale).u32(mediaDuration).u16(0x55c4).u16(0); // language "und"
    const hdlr = new Bytes().u32(0).str("vide").zeros(12).str("VideoHandler").u8(0);
    const vmhd = new Bytes().u16(0).zeros(6);
    const dref = new Bytes().u32(1).raw(fullBox("url ", 0, 1, new Uint8Array(0)));

    const avc1 = new Bytes()
      .zeros(6)
      .u16(1) // data_reference_index
      .zeros(16)
      .u16(width)
      .u16(height)
      .u32(0x00480000) // 72 dpi
      .u32(0x00480000)
      .u32(0)
      .u16(1) // frame_count
      .zeros(32) // compressorname
      .u16(0x0018) // depth
      .u16(0xffff) // pre_defined = -1
      .raw(box("avcC", this.description ?? new Uint8Array(0)));
    const stsd = new Bytes().u32(1).raw(box("avc1", avc1.done()));
    const stts = new Bytes().u32(1).u32(n).u32(TIMESCALE);
    const stss = new Bytes().u32(this.keys.length);
    for (const k of this.keys) stss.u32(k);
    const stsc = new Bytes().u32(1).u32(1).u32(n).u32(1);
    const stsz = new Bytes().u32(0).u32(n);
    for (const s of this.sizes) stsz.u32(s);
    const stco = new Bytes().u32(1).u32(dataOffset);

    const stbl = box(
      "stbl",
      fullBox("stsd", 0, 0, stsd.done()),
      fullBox("stts", 0, 0, stts.done()),
      fullBox("stss", 0, 0, stss.done()),
      fullBox("stsc", 0, 0, stsc.done()),
      fullBox("stsz", 0, 0, stsz.done()),
      fullBox("stco", 0, 0, stco.done()),
    );
    const minf = box("minf", fullBox("vmhd", 0, 1, vmhd.done()), box("dinf", fullBox("dref", 0, 0, dref.done())), stbl);
    const mdia = box("mdia", fullBox("mdhd", 0, 0, mdhd.done()), fullBox("hdlr", 0, 0, hdlr.done()), minf);
    const trak = box("trak", fullBox("tkhd", 0, 3, tkhd.done()), mdia);
    return box("moov", fullBox("mvhd", 0, 0, mvhd.done()), trak);
  }
}
