// /api/matches: the app's list of matches, the shipped ones and the ones the cloud published
// (edge/store.ts). The root _middleware has already checked the sign-in.

import shipped from "../../src/data/matches.json";
import { type Catalog, matchesHandler, type StoreEnv } from "../../edge/store";

const handle = matchesHandler(shipped as Catalog);

export const onRequest = ({ request, env }: { request: Request; env: StoreEnv }) => handle(request, env);
