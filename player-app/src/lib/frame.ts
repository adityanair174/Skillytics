// The claim frame, prepared once: a dark, desaturated copy (the world before the light)
// and a barely warmed copy (what the light reveals).

export interface Prepared {
  dark: HTMLCanvasElement;
  lit: HTMLCanvasElement;
  w: number;
  h: number;
}

export function prepareFrame(img: HTMLImageElement): Prepared {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const dark = document.createElement("canvas");
  dark.width = w;
  dark.height = h;
  const d = dark.getContext("2d") as CanvasRenderingContext2D;
  d.drawImage(img, 0, 0);
  d.globalCompositeOperation = "saturation";
  d.fillStyle = "hsl(0 0% 50% / 0.72)";
  d.fillRect(0, 0, w, h);
  d.globalCompositeOperation = "source-over";
  d.fillStyle = "rgba(10,15,18,0.84)";
  d.fillRect(0, 0, w, h);

  const lit = document.createElement("canvas");
  lit.width = w;
  lit.height = h;
  const l = lit.getContext("2d") as CanvasRenderingContext2D;
  l.drawImage(img, 0, 0);
  // Inside the light the footage resolves to its real colour, warmed only slightly.
  l.globalCompositeOperation = "soft-light";
  l.fillStyle = "rgba(225,240,205,0.1)";
  l.fillRect(0, 0, w, h);
  return { dark, lit, w, h };
}
