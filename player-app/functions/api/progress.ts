// /api/progress: a signed-in player's own progress, kept with their sign-in (edge/progress.ts). The
// root _middleware has already checked the sign-in; the handler checks it again for the email.

import { progressHandler, type ProgressEnv } from "../../edge/progress";

const handle = progressHandler();

export const onRequest = ({ request, env }: { request: Request; env: ProgressEnv }) => handle(request, env);
