// The build that goes live at skillytics.pro (npm run build:site, npm run deploy): the homepage
// and the privacy page. The versions/ design shelf stays a local tool and is never published.
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

import shelf from './vite.config.js';

export default defineConfig({
  ...shelf,
  build: {
    ...shelf.build,
    rollupOptions: {
      ...shelf.build?.rollupOptions,
      input: [fileURLToPath(new URL('./index.html', import.meta.url)), fileURLToPath(new URL('./privacy.html', import.meta.url))],
    },
  },
});
