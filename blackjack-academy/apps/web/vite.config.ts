import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { VitePWA } from 'vite-plugin-pwa';

/** `ARTIFACT=1`: build for a sandboxed embed (no service worker), into dist-artifact. */
const artifact = process.env.ARTIFACT === '1';

export default defineConfig({
  base: './',
  define: { __ARTIFACT__: JSON.stringify(artifact) },
  build: { outDir: artifact ? 'dist-artifact' : 'dist' },
  plugins: [
    react(),
    tailwindcss(),
    VitePWA({
      disable: artifact,
      registerType: 'autoUpdate',
      injectRegister: null,
      includeAssets: ['icon.svg'],
      manifest: {
        name: 'Blackjack Academy (practice only)',
        short_name: 'BJ Academy',
        description: 'Training tool for basic strategy and card counting. Practice chips only.',
        theme_color: '#0f172a',
        background_color: '#0f172a',
        display: 'standalone',
        start_url: './',
        icons: [{ src: 'icon.svg', sizes: 'any', type: 'image/svg+xml', purpose: 'any' }],
      },
      workbox: { globPatterns: ['**/*.{js,css,html,svg,woff2}'], navigateFallback: 'index.html' },
    }),
  ],
  worker: { format: 'es' },
  server: { host: '127.0.0.1' },
  test: {
    include: ['src/**/*.test.ts'],
    environment: 'node',
  },
});
