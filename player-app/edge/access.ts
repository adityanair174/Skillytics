// The lock in front of the player app. Cloudflare Access signs players in by email (only the
// addresses on its list get a code) and adds a signed token to every request it lets through.
// This checks that token before anything is served: the page, the scripts and the data files,
// which hold frames, crops and footage of real players. A request without a valid token gets the
// locked page, so a missing or broken Access setup shows nothing rather than everything.
// Runs on Cloudflare's edge from functions/_middleware.ts; set up in docs/launch/skillytics-pro.md.

import { createRemoteJWKSet, jwtVerify, type JWTVerifyGetKey } from "jose";

export interface AccessEnv {
  /** The Zero Trust team domain, e.g. https://skillytics.cloudflareaccess.com */
  ACCESS_TEAM_DOMAIN?: string;
  /** The Access application's AUD tag; several, comma-separated, if more than one application fronts the app. */
  ACCESS_AUD?: string;
  /** Where players sign in, linked from the locked page. */
  APP_ORIGIN?: string;
}

export type Verdict = { ok: true; email: string } | { ok: false; reason: string };

/** The public keys that sign a team's tokens. */
export type TeamKeys = (teamOrigin: string) => JWTVerifyGetKey;

/** Fetches a team's keys from Access and keeps them for as long as the worker lives. */
export function remoteTeamKeys(): TeamKeys {
  const sets = new Map<string, JWTVerifyGetKey>();
  return (teamOrigin) => {
    let keys = sets.get(teamOrigin);
    if (!keys) {
      keys = createRemoteJWKSet(new URL("/cdn-cgi/access/certs", teamOrigin));
      sets.set(teamOrigin, keys);
    }
    return keys;
  };
}

/** "skillytics.cloudflareaccess.com/" and "https://skillytics.cloudflareaccess.com" both mean the latter. */
export function originOf(value: string | undefined): string | null {
  const raw = value?.trim();
  if (!raw) return null;
  try {
    const url = new URL(raw.includes("://") ? raw : `https://${raw}`);
    return url.protocol === "https:" || url.protocol === "http:" ? url.origin : null;
  } catch {
    return null;
  }
}

export async function verifyAccess(request: Request, env: AccessEnv, keys: TeamKeys): Promise<Verdict> {
  const team = originOf(env.ACCESS_TEAM_DOMAIN);
  const audiences = (env.ACCESS_AUD ?? "").split(",").map((aud) => aud.trim()).filter(Boolean);
  if (!team || audiences.length === 0) return { ok: false, reason: "ACCESS_TEAM_DOMAIN or ACCESS_AUD is not set" };
  const token = request.headers.get("Cf-Access-Jwt-Assertion");
  if (!token) return { ok: false, reason: "no Access token on the request" };
  try {
    const { payload } = await jwtVerify(token, keys(team), { issuer: team, audience: audiences, algorithms: ["RS256"] });
    // People sign in with an email; service tokens carry none and aren't let in.
    if (typeof payload.email !== "string" || !payload.email) return { ok: false, reason: "the token has no email" };
    return { ok: true, email: payload.email };
  } catch (error) {
    return { ok: false, reason: `the token was rejected (${error instanceof Error ? error.message : String(error)})` };
  }
}

/**
 * Serves `next()` only to signed-in players; everyone else gets the locked page, and a call to the
 * API a 401 it can read (the app then offers "Sign in again": src/data/session.ts).
 */
export function accessGuard(keys: TeamKeys = remoteTeamKeys()) {
  return async (request: Request, env: AccessEnv, next: () => Promise<Response>): Promise<Response> => {
    const verdict = await verifyAccess(request, env, keys);
    if (!verdict.ok) {
      const path = new URL(request.url).pathname;
      console.warn(`locked ${path}: ${verdict.reason}`);
      return path.startsWith("/api/") ? signedOutAnswer() : lockedPage(request, env);
    }
    const response = await next();
    const served = new Response(response.body, response);
    served.headers.set("X-Robots-Tag", "noindex, nofollow");
    // Pages lets any site read static files (CORS *); the app only ever reads its own.
    served.headers.delete("Access-Control-Allow-Origin");
    return served;
  };
}

/** The API's answer to a call without a sign-in: JSON, never the HTML locked page. */
export function signedOutAnswer(): Response {
  return new Response(JSON.stringify({ error: "signed_out" }), {
    status: 401,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store", "X-Robots-Tag": "noindex, nofollow" },
  });
}

const escapeHtml = (text: string) =>
  text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

export function lockedPage(request: Request, env: AccessEnv): Response {
  const signIn = originOf(env.APP_ORIGIN);
  // On the sign-in address itself, a missing token means Access isn't switched on yet: a link back would loop.
  const elsewhere = signIn !== null && signIn !== new URL(request.url).origin;
  const action = elsewhere
    ? `<a href="${escapeHtml(signIn)}/">Sign in at ${escapeHtml(new URL(signIn).host)}</a>`
    : "<p>Sign-in isn't open yet. Check back soon.</p>";
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Skillytics</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px; box-sizing: border-box;
    background: #f7f8fa; color: #20242b; font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 26rem; }
  h1 { margin: 0 0 8px; font-size: 1.6rem; line-height: 1.2; letter-spacing: -0.02em; }
  p { margin: 0 0 20px; color: #5b6170; }
  a { display: inline-block; padding: 12px 18px; border-radius: 999px; background: #d7ff53; color: #20242b;
    font-weight: 700; text-decoration: none; }
</style>
</head>
<body>
<main>
  <h1>The Skillytics app is for invited players.</h1>
  <p>Sign in with the email address your invite went to.</p>
  ${action}
</main>
</body>
</html>
`;
  return new Response(html, {
    status: 403,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Robots-Tag": "noindex, nofollow",
    },
  });
}
