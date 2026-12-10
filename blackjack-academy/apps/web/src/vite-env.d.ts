/// <reference types="vite/client" />
/// <reference types="vite-plugin-pwa/client" />

/** True in the sandboxed artifact build (no service worker, no downloads). */
declare const __ARTIFACT__: boolean;
