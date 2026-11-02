import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import { localStore } from "./scripts/local-store";

export default defineConfig({
  // localStore: matches published to player-app/.store show up in `npm run dev` (scripts/local-store.ts)
  plugins: [react(), localStore()],
  server: { port: 5180, host: "127.0.0.1" },
  preview: { port: 5181, host: "127.0.0.1" },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
