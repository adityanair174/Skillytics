import { createLocalJWKSet, exportJWK, generateKeyPair, SignJWT } from "jose";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { accessGuard, originOf, verifyAccess, type AccessEnv, type TeamKeys } from "../edge/access";
import { onRequest } from "../functions/_middleware";

const TEAM = "https://skillytics.cloudflareaccess.com";
const AUD = "4714c1358e65fe4b408ad6d432a5f878f08194bdb4752441fd56faefa9b2b6f2";
const env: AccessEnv = { ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD, APP_ORIGIN: "https://app.skillytics.pro" };

let signingKey: CryptoKey;
let strangerKey: CryptoKey;
let keys: TeamKeys;

beforeAll(async () => {
  const team = await generateKeyPair("RS256", { extractable: true });
  const stranger = await generateKeyPair("RS256", { extractable: true });
  signingKey = team.privateKey;
  strangerKey = stranger.privateKey;
  const jwk = { ...(await exportJWK(team.publicKey)), kid: "team-key", alg: "RS256" };
  keys = (origin) => {
    if (origin !== TEAM) throw new Error(`asked for the keys of ${origin}`);
    return createLocalJWKSet({ keys: [jwk] });
  };
});

function token(claims: { email?: string; aud?: string; iss?: string; exp?: string | number } = {}, key = signingKey) {
  return new SignJWT(claims.email === undefined ? { email: "player@example.com" } : claims.email ? { email: claims.email } : {})
    .setProtectedHeader({ alg: "RS256", kid: "team-key" })
    .setIssuer(claims.iss ?? TEAM)
    .setAudience(claims.aud ?? AUD)
    .setIssuedAt()
    .setExpirationTime(claims.exp ?? "1h")
    .sign(key);
}

const request = (path: string, jwt?: string, host = "https://app.skillytics.pro") =>
  new Request(`${host}${path}`, { headers: jwt ? { "Cf-Access-Jwt-Assertion": jwt } : {} });

const served = () =>
  new Response("match data", { status: 200, headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" } });

describe("who gets in", () => {
  it("lets a signed-in player through and keeps the app out of search engines", async () => {
    const next = vi.fn(async () => served());
    const response = await accessGuard(keys)(request("/data/game4/match.json", await token()), env, next);
    expect(next).toHaveBeenCalledOnce();
    expect(response.status).toBe(200);
    expect(await response.text()).toBe("match data");
    expect(response.headers.get("X-Robots-Tag")).toBe("noindex, nofollow");
    expect(response.headers.get("Content-Type")).toBe("application/json");
    expect(response.headers.has("Access-Control-Allow-Origin")).toBe(false);
  });

  it("reads the email from the sign-in", async () => {
    const verdict = await verifyAccess(request("/", await token({ email: "arjun@example.com" })), env, keys);
    expect(verdict).toEqual({ ok: true, email: "arjun@example.com" });
  });

  it("passes partial responses through untouched, so the replay footage can seek", async () => {
    const next = async () => new Response("part", { status: 206, headers: { "Content-Range": "bytes 0-3/29950095" } });
    const response = await accessGuard(keys)(request("/data/game4/replay/left.mp4", await token()), env, next);
    expect(response.status).toBe(206);
    expect(response.headers.get("Content-Range")).toBe("bytes 0-3/29950095");
  });

  it("accepts any of several applications' tags", async () => {
    const both = { ...env, ACCESS_AUD: `${"a".repeat(64)}, ${AUD}` };
    expect((await verifyAccess(request("/", await token()), both, keys)).ok).toBe(true);
  });

  it("takes the team domain with or without https:// and a trailing slash", async () => {
    for (const domain of ["skillytics.cloudflareaccess.com", `${TEAM}/`, ` ${TEAM} `]) {
      expect((await verifyAccess(request("/", await token()), { ...env, ACCESS_TEAM_DOMAIN: domain }, keys)).ok).toBe(true);
    }
  });
});

describe("who doesn't", () => {
  const refused = async (jwt: string | undefined, settings: AccessEnv = env) => {
    const next = vi.fn(async () => served());
    const response = await accessGuard(keys)(request("/data/game4/claim.jpg", jwt), settings, next);
    expect(next).not.toHaveBeenCalled();
    expect(response.status).toBe(403);
    expect(await response.text()).not.toContain("match data");
    return response;
  };

  it("refuses a request that never went through Access", async () => {
    await refused(undefined);
  });

  it("refuses everything until the lock is configured", async () => {
    await refused(await token(), { APP_ORIGIN: env.APP_ORIGIN });
    await refused(await token(), { ...env, ACCESS_AUD: " , " });
    await refused(await token(), { ...env, ACCESS_TEAM_DOMAIN: "" });
  });

  it("refuses a token for another application", async () => {
    await refused(await token({ aud: "b".repeat(64) }));
  });

  it("refuses a token from another team", async () => {
    await refused(await token({ iss: "https://someone-else.cloudflareaccess.com" }));
  });

  it("refuses an expired token", async () => {
    await refused(await token({ exp: Math.floor(Date.now() / 1000) - 60 }));
  });

  it("refuses a token signed by anyone but the team", async () => {
    await refused(await token({}, strangerKey));
  });

  it("refuses an unsigned token", async () => {
    const header = Buffer.from(JSON.stringify({ alg: "none", typ: "JWT" })).toString("base64url");
    const body = Buffer.from(JSON.stringify({ email: "player@example.com", iss: TEAM, aud: AUD, exp: 9e9 })).toString("base64url");
    await refused(`${header}.${body}.`);
  });

  it("refuses a sign-in without an email", async () => {
    await refused(await token({ email: "" }));
  });

  it("refuses garbage", async () => {
    await refused("not-a-token");
  });
});

describe("the locked page", () => {
  it("sends people on other addresses to the sign-in", async () => {
    const response = await accessGuard(keys)(request("/", undefined, "https://skillytics-app.pages.dev"), env, async () => served());
    const html = await response.text();
    expect(response.headers.get("Cache-Control")).toBe("no-store");
    expect(html).toContain('href="https://app.skillytics.pro/"');
    expect(html).toContain("Sign in at app.skillytics.pro");
  });

  it("doesn't link to itself when Access isn't in front of the sign-in address yet", async () => {
    const html = await (await accessGuard(keys)(request("/"), env, async () => served())).text();
    expect(html).not.toContain("<a ");
    expect(html).toContain("Sign-in isn't open yet");
  });

  it("only ever links to a web address", async () => {
    for (const origin of ["javascript:alert(1)", "data:text/html,hi", "not a url"]) {
      const response = await accessGuard(keys)(request("/", undefined, "https://skillytics-app.pages.dev"), { ...env, APP_ORIGIN: origin }, async () => served());
      expect(await response.text()).not.toContain("<a ");
    }
    expect(originOf("javascript:alert(1)")).toBeNull();
    expect(originOf("https://app.skillytics.pro/some/path")).toBe("https://app.skillytics.pro");
  });
});

describe("the API without a sign-in", () => {
  it("answers with a 401 the app can read, not the locked page", async () => {
    const next = vi.fn(async () => served());
    const response = await accessGuard(keys)(request("/api/progress"), env, next);
    expect(next).not.toHaveBeenCalled();
    expect(response.status).toBe(401);
    expect(response.headers.get("Content-Type")).toBe("application/json");
    expect(response.headers.get("Cache-Control")).toBe("no-store");
    expect(await response.json()).toEqual({ error: "signed_out" });
  });

  it("says the same when the sign-in has run out", async () => {
    const expired = await token({ exp: Math.floor(Date.now() / 1000) - 60 });
    const response = await accessGuard(keys)(request("/api/tags/prokick_m1", expired), env, async () => served());
    expect(response.status).toBe(401);
  });

  it("still serves a signed-in call", async () => {
    const response = await accessGuard(keys)(request("/api/matches", await token()), env, async () => served());
    expect(response.status).toBe(200);
  });

  it("keeps the locked page for everything outside /api/", async () => {
    for (const path of ["/", "/api", "/apidocs", "/data/game4/match.json"]) {
      expect((await accessGuard(keys)(request(path), env, async () => served())).status).toBe(403);
    }
  });
});

describe("the deployed entry point", () => {
  it("locks a request without a sign-in", async () => {
    const next = vi.fn(async () => served());
    const response = await onRequest({ request: request("/data/game4/match.json"), env, next });
    expect(response.status).toBe(403);
    expect(next).not.toHaveBeenCalled();
  });

  it("answers the API with a 401", async () => {
    const next = vi.fn(async () => served());
    const response = await onRequest({ request: request("/api/progress"), env, next });
    expect(response.status).toBe(401);
    expect(next).not.toHaveBeenCalled();
  });
});
