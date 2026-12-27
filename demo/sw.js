// SPDX-License-Identifier: MIT
// Lets the demo page reload without a connection. Registered only after the
// visitor has loaded the model. It keeps this page's own files and the pinned
// ONNX Runtime build; EdgeInfer keeps the model in its own cache.

const ORT_BASE = new URL(self.location.href).searchParams.get('ort') ?? '';
const PINNED = /^https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@\d+\.\d+\.\d+\/dist\/$/.test(ORT_BASE);
const CACHE = 'edgeinfer-demo-shell';

const PAGE_FILES = ['./', './demo.css', './app.mjs', './core.mjs', './engine.mjs', './passages.mjs', '../dist/index.mjs']
  .map((path) => new URL(path, self.location.href).href);
const ORT_FILES = PINNED
  ? ['ort.bundle.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm'].map((name) => ORT_BASE + name)
  : [];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(PAGE_FILES);
    // A pinned version never changes, so files already here are not fetched again.
    for (const url of ORT_FILES) if (!(await cache.match(url))) await cache.add(url);
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    const wanted = new Set([...PAGE_FILES, ...ORT_FILES]);
    for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
  })());
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  url.search = '';
  url.hash = '';

  if (ORT_FILES.includes(url.href)) {
    event.respondWith((async () => (await caches.match(url.href, { cacheName: CACHE })) ?? fetch(request))());
    return;
  }
  // The page's own files: newest copy while online, saved copy otherwise.
  const file = url.href.endsWith('/index.html') ? url.href.slice(0, -'index.html'.length) : url.href;
  if (!PAGE_FILES.includes(file)) return; // Everything else, the model included, is not touched here.
  event.respondWith((async () => {
    let response;
    try {
      response = await fetch(request);
    } catch (error) {
      const saved = await caches.match(file, { cacheName: CACHE });
      if (saved) return saved;
      throw error;
    }
    if (response.ok) {
      const copy = response.clone();
      event.waitUntil(caches.open(CACHE).then((cache) => cache.put(file, copy)).catch(() => {}));
    }
    return response;
  })());
});
