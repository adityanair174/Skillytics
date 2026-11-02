// /store/<key>: a file of a match the cloud published, from the MATCHES bucket (edge/store.ts). The
// root _middleware has already checked the sign-in.

import { type StoreEnv, storeHandler } from "../../edge/store";

const handle = storeHandler();

export const onRequest = ({ request, env, params }: { request: Request; env: StoreEnv; params: { path?: string | string[] } }) =>
  handle(request, env, Array.isArray(params.path) ? params.path.join("/") : (params.path ?? ""));
