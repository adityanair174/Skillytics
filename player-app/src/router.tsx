import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type AnchorHTMLAttributes,
  type MouseEvent,
  type ReactNode,
} from "react";
import { flushSync } from "react-dom";
import { reducedMotionNow } from "./lib/motion";

// A tiny history router. Route changes run inside a View Transition where the
// browser supports it, so screens cross-fade like a cut between camera angles.

interface RouterValue {
  path: string;
  hash: string;
  navigate: (to: string, options?: { replace?: boolean; transition?: boolean; before?: () => void }) => void;
}

const RouterContext = createContext<RouterValue | null>(null);

type ViewTransitionDoc = Document & { startViewTransition?: (cb: () => void) => unknown };

function current(): { path: string; hash: string } {
  return { path: window.location.pathname, hash: window.location.hash };
}

export function Router({ children }: { children: ReactNode }) {
  const [location, setLocation] = useState(current);

  useEffect(() => {
    const onPop = () => setLocation(current());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = useCallback<RouterValue["navigate"]>((to, options = {}) => {
    const url = new URL(to, window.location.href);
    const apply = () => {
      if (options.replace) window.history.replaceState(null, "", url);
      else window.history.pushState(null, "", url);
      flushSync(() => {
        options.before?.();
        setLocation({ path: url.pathname, hash: url.hash });
      });
      if (url.hash) document.querySelector(url.hash)?.scrollIntoView({ block: "start" });
      else window.scrollTo(0, 0);
    };
    const doc = document as ViewTransitionDoc;
    if (options.transition !== false && doc.startViewTransition && !reducedMotionNow()) doc.startViewTransition(apply);
    else apply();
  }, []);

  const value = useMemo(() => ({ ...location, navigate }), [location, navigate]);
  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter(): RouterValue {
  const value = useContext(RouterContext);
  if (!value) throw new Error("useRouter outside Router");
  return value;
}

export function Link({
  to,
  children,
  onClick,
  ...rest
}: { to: string; children: ReactNode } & AnchorHTMLAttributes<HTMLAnchorElement>) {
  const { navigate } = useRouter();
  const handle = (event: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(event);
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    navigate(to);
  };
  return (
    <a href={to} onClick={handle} {...rest}>
      {children}
    </a>
  );
}
