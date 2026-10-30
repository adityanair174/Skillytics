import type { ReactNode } from "react";
import { useDetect } from "../lib/motion";

/** Detect: arrives as a lock-on the first time it enters view. */
export function Reveal({ children, className = "", delay = 0, as = "div" }: { children: ReactNode; className?: string; delay?: 0 | 1 | 2 | 3; as?: "div" | "section" | "li" }) {
  const ref = useDetect<HTMLElement>();
  const Tag = as;
  return (
    <Tag ref={ref as never} className={`detect ${delay ? `d${delay}` : ""} ${className}`}>
      {children}
    </Tag>
  );
}
