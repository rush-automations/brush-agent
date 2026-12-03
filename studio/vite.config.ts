import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  resolve: {
    alias: {
      'brush-wasm': fileURLToPath(new URL('../../brush-3d/bindings/wasm/pkg/brush_wasm.js', import.meta.url)),
      '@brush/web-editor': fileURLToPath(new URL('../../brush-3d/packages/web-editor/src/index.ts', import.meta.url)),
    },
    dedupe: ['three'],
  },
  server: {
    port: 5178,
    fs: { allow: ['../..'] },
    proxy: {
      '/api': 'http://127.0.0.1:8765',
    },
  },
});
