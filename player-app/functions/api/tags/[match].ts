// /api/tags/<match>: a signed-in player's own tags for one match (edge/tags.ts). The root
// _middleware has already checked the sign-in; the handler checks it again for the email.

import { tagsHandler, type TagsEnv } from "../../../edge/tags";

const handle = tagsHandler();

export const onRequest = ({ request, env, params }: { request: Request; env: TagsEnv; params: { match?: string | string[] } }) =>
  handle(request, env, Array.isArray(params.match) ? params.match.join("/") : (params.match ?? ""));
