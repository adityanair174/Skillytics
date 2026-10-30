import { type RefObject, useEffect, useRef, useState } from "react";

// FLOODLIGHT motion verbs: Detect (arrive), Track (follow), Transform (once), Progress (accumulate).
export const EASE_DETECT = "cubic-bezier(0.16, 1, 0.3, 1)";
export const EASE_TRANSFORM = "cubic-bezier(0.65, 0, 0.35, 1)";

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const easeOutCubic = (t: number) => 1 - (1 - t) ** 3;
export const easeInOutCubic = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
export const smoothstep = (a: number, b: number, v: number) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Frame-rate independent lerp factor: `rate` is the per-frame factor at 60 fps. */
export const follow = (rate: number, dt: number) => 1 - (1 - rate) ** (dt * 60);

function query(q: string): MediaQueryList | null {
  return typeof window !== "undefined" && window.matchMedia ? window.matchMedia(q) : null;
}

export function useMediaQuery(q: string): boolean {
  const [match, setMatch] = useState(() => query(q)?.matches ?? false);
  useEffect(() => {
    const mql = query(q);
    if (!mql) return;
    const on = () => setMatch(mql.matches);
    on();
    mql.addEventListener("change", on);
    return () => mql.removeEventListener("change", on);
  }, [q]);
  return match;
}

export const useReducedMotion = () => useMediaQuery("(prefers-reduced-motion: reduce)");
export const useCoarsePointer = () => useMediaQuery("(pointer: coarse)");

export function reducedMotionNow(): boolean {
  return query("(prefers-reduced-motion: reduce)")?.matches ?? false;
}

export function useInView<T extends Element>(ref: RefObject<T | null>, rootMargin = "0px", once = false): boolean {
  const [inView, setInView] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([entry]) => {
        setInView(entry.isIntersecting);
        if (entry.isIntersecting && once) io.disconnect();
      },
      { rootMargin },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [ref, rootMargin, once]);
  return inView;
}

/** One requestAnimationFrame loop; stops while inactive or while the tab is hidden. */
export function useFrame(callback: (dt: number, now: number) => void, active: boolean): void {
  const cb = useRef(callback);
  cb.current = callback;
  useEffect(() => {
    if (!active) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (!document.hidden) cb.current(dt, now);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active]);
}

/** Adds `is-in` once an element enters view: the Detect arrival. */
export function useDetect<T extends HTMLElement>(): RefObject<T | null> {
  const ref = useRef<T | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (reducedMotionNow()) {
      el.classList.add("is-in");
      return;
    }
    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          el.classList.add("is-in");
          io.disconnect();
        }
      },
      { rootMargin: "0px 0px -8% 0px" },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return ref;
}
