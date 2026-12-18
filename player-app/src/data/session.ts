import { useSyncExternalStore } from "react";

// Cloudflare Access signs everyone out after its session length. A page that's already open keeps
// running, but its next call to /api meets Access's redirect to the sign-in page or, past Access,
// edge/access.ts's 401. apiFetch spots both and flips one flag, which App shows as a "Sign in
// again" bar (components/SignedOutBar.tsx), so progress and taps don't fail out of sight. Nothing
// is lost meanwhile: progress stays on this phone and is merged and sent on the next start
// (sync.ts), and taps that didn't go are sent again then (useTagSync in tags.ts).

let signedOut = false;
const listeners = new Set<() => void>();

/** Access's redirect to the sign-in page (not followed, so opaque), or the app's own 401. */
export function isSignedOutResponse(res: Response): boolean {
  return res.type === "opaqueredirect" || res.status === 401;
}

export function markSignedOut(): void {
  if (signedOut) return;
  signedOut = true;
  listeners.forEach((listener) => listener());
}

export const isSignedOut = (): boolean => signedOut;

/**
 * fetch for the app's own /api. It never follows a redirect: no /api route redirects, and Access's
 * goes to another origin, which a followed fetch can only report as a network error.
 */
export async function apiFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const res = await fetch(input, { credentials: "same-origin", ...init, redirect: "manual" });
  if (isSignedOutResponse(res)) markSignedOut();
  return res;
}

export function useSignedOut(): boolean {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    isSignedOut,
    () => false,
  );
}
