import { describe, expect, it, vi } from "vitest";

// Spotting a sign-in that ran out mid-visit (src/data/session.ts), against a stand-in fetch.

async function fresh(answer: () => Response) {
  vi.resetModules();
  const calls: RequestInit[] = [];
  vi.stubGlobal("fetch", async (_input: RequestInfo | URL, init: RequestInit = {}) => {
    calls.push(init);
    return answer();
  });
  const session = await import("../src/data/session");
  return { session, calls };
}

// What fetch gives for a redirect it was told not to follow (a real Response can't have status 0).
const accessRedirect = () => ({ type: "opaqueredirect", status: 0, ok: false, headers: new Headers() }) as unknown as Response;

describe("signed out mid-visit", () => {
  it("notes Access's redirect to the sign-in page, and never follows it", async () => {
    const { session, calls } = await fresh(accessRedirect);
    expect(session.isSignedOut()).toBe(false);
    const res = await session.apiFetch("/api/progress", { method: "PUT", body: "{}" });
    expect(res.ok).toBe(false);
    expect(session.isSignedOut()).toBe(true);
    expect(calls[0]).toMatchObject({ method: "PUT", body: "{}", redirect: "manual", credentials: "same-origin" });
  });

  it("notes the app's own 401", async () => {
    const { session } = await fresh(() => new Response(JSON.stringify({ error: "signed_out" }), { status: 401 }));
    await session.apiFetch("/api/tags/prokick_m1");
    expect(session.isSignedOut()).toBe(true);
  });

  it("leaves success, a missing route and a server error alone", async () => {
    for (const status of [200, 404, 500, 503]) {
      const { session } = await fresh(() => new Response("{}", { status }));
      await session.apiFetch("/api/progress");
      expect(session.isSignedOut()).toBe(false);
    }
  });

  it("lets a call choose its credentials, but not to follow redirects", async () => {
    const { session, calls } = await fresh(() => new Response("{}", { status: 200 }));
    await session.apiFetch("/api/progress", { credentials: "omit", redirect: "follow" });
    expect(calls[0]).toMatchObject({ credentials: "omit", redirect: "manual" });
  });
});
