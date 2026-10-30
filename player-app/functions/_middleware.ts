// Every request to the deployed app passes through here first (Cloudflare Pages runs a root
// _middleware for all paths, static files included): the sign-in check (edge/access.ts), then
// byte ranges for the replay footage, which Pages doesn't do itself (edge/ranges.ts).

import { accessGuard, type AccessEnv } from "../edge/access";
import { withRanges } from "../edge/ranges";

const guard = accessGuard();

export const onRequest = ({ request, env, next }: { request: Request; env: AccessEnv; next: () => Promise<Response> }) =>
  guard(request, env, async () => withRanges(request, await next()));
