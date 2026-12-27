// SPDX-License-Identifier: MIT
// demo/sw.js in a VM with stand-in caches and network, plus the page side of it.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { ortBaseFrom, saveForOffline, watchRequests } from '../demo/engine.mjs';

const source = readFileSync(new URL('../demo/sw.js', import.meta.url), 'utf8');
const html = readFileSync(new URL('../demo/index.html', import.meta.url), 'utf8');
const ORT = ortBaseFrom(html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]);
const SITE = 'https://itsoumya-d.github.io/edgeinfer/';

function worker(ort = ORT) {
  const network = { online: true, fetched: [] };
  const saved = new Map();
  const key = (request) => (typeof request === 'string' ? request : request.url);
  const doFetch = async (request) => {
    if (!network.online) throw new TypeError('Failed to fetch');
    network.fetched.push(key(request));
    return new Response(`network:${key(request)}`);
  };
  const cache = {
    match: async (request) => saved.get(key(request))?.clone(),
    put: async (request, response) => { saved.set(key(request), response); },
    add: async (url) => { saved.set(url, await doFetch(url)); },
    addAll: async (urls) => { for (const url of urls) saved.set(url, await doFetch(url)); },
    keys: async () => [...saved.keys()].map((url) => ({ url })),
    delete: async (request) => saved.delete(key(request)),
  };
  const handlers = {};
  const context = {
    URL, Response, fetch: doFetch,
    caches: { open: async () => cache, match: cache.match },
    self: {
      location: new URL(`${SITE}demo/sw.js?ort=${encodeURIComponent(ort)}`),
      addEventListener: (type, handler) => { handlers[type] = handler; },
      skipWaiting: async () => {},
    },
  };
  vm.runInNewContext(source, context);
  const life = async (type) => { const waits = []; handlers[type]({ waitUntil: (p) => waits.push(p) }); await Promise.all(waits); };
  /** The answer the worker gives, or undefined when it leaves the request to the browser. */
  const get = async (url, method = 'GET') => {
    let answer;
    const waits = [];
    handlers.fetch({ request: { url, method }, respondWith: (p) => { answer = p; }, waitUntil: (p) => waits.push(p) });
    const response = await answer;
    await Promise.all(waits);
    return response?.text();
  };
  return { network, saved, life, get };
}

describe('demo service worker', () => {
  test('after install, the page and the engine load without a connection', async () => {
    const sw = worker();
    await sw.life('install');
    await sw.life('activate');
    sw.network.online = false;
    for (const url of [`${SITE}demo/`, `${SITE}demo/index.html`, `${SITE}demo/?from=hn`, `${SITE}demo/app.mjs`, `${SITE}dist/index.mjs`,
      `${ORT}ort.bundle.min.mjs`, `${ORT}ort-wasm-simd-threaded.jsep.mjs`, `${ORT}ort-wasm-simd-threaded.jsep.wasm`]) {
      assert.match(await sw.get(url), /^network:https:/, url);
    }
  });

  test('covers every module the page imports', async () => {
    const sw = worker();
    await sw.life('install');
    for (const [, path] of [...html.matchAll(/(?:href|from)[= ]['"](\.\/[a-z]+\.(?:mjs|css))['"]/g)]) assert.ok(sw.saved.has(new URL(path, `${SITE}demo/`).href), path);
    for (const file of ['app', 'engine', 'core']) {
      for (const [, path] of readFileSync(new URL(`../demo/${file}.mjs`, import.meta.url), 'utf8').matchAll(/from '(\.\/[^']+)'/g)) {
        assert.ok(sw.saved.has(new URL(path, `${SITE}demo/`).href), path);
      }
    }
  });

  test('while online the page comes from the network, the pinned engine from the cache', async () => {
    const sw = worker();
    await sw.life('install');
    sw.network.fetched.length = 0;
    await sw.get(`${SITE}demo/app.mjs`);
    await sw.get(`${ORT}ort.bundle.min.mjs`);
    assert.deepEqual(sw.network.fetched, [`${SITE}demo/app.mjs`]);
  });

  test('stays out of the way of the model, other pages and non-GET requests', async () => {
    const sw = worker();
    await sw.life('install');
    assert.equal(await sw.get('https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx'), undefined);
    assert.equal(await sw.get(`${SITE}index.html`), undefined);
    assert.equal(await sw.get(`${SITE}demo/`, 'POST'), undefined);
  });

  test('a new engine version replaces the old files', async () => {
    const sw = worker();
    sw.saved.set('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.0.0/dist/ort.bundle.min.mjs', new Response('old'));
    await sw.life('install');
    await sw.life('activate');
    assert.ok(![...sw.saved.keys()].some((url) => url.includes('@1.0.0')));
    assert.ok(sw.saved.has(`${ORT}ort.bundle.min.mjs`));
  });

  test('ignores an engine address that is not the pinned CDN folder', async () => {
    const sw = worker('https://evil.invalid/npm/onnxruntime-web@1.27.0/dist/');
    await sw.life('install');
    assert.ok([...sw.saved.keys()].every((url) => url.startsWith(SITE)));
  });
});

describe('saveForOffline', () => {
  const container = (states) => {
    const listeners = [];
    const installing = { state: 'installing', addEventListener: (_, listener) => listeners.push(listener) };
    return {
      register: async (url) => {
        assert.equal(url, `./sw.js?ort=${encodeURIComponent(ORT)}`);
        setTimeout(() => { for (const state of states) { installing.state = state; listeners.forEach((l) => l()); } });
        return { installing };
      },
    };
  };

  test('claims success only once the worker is active', async () => {
    assert.equal((await saveForOffline(container(['installed', 'activating', 'activated']), ORT)).ok, true);
  });

  for (const [name, input, timeout] of [
    ['no service worker support', undefined],
    ['a failed install', container(['redundant'])],
    ['a refused registration', { register: async () => { throw new Error('storage is blocked'); } }],
    ['an install that never finishes', container(['installed']), 20],
  ]) {
    test(`${name} is reported, not thrown`, async () => {
      const result = await saveForOffline(input, ORT, timeout);
      assert.equal(result.ok, false);
      assert.match(result.detail, /a reload needs a connection/);
    });
  }
});

test('watchRequests observes resource entries from the start of the page', () => {
  let observer;
  class Observer {
    constructor(callback) { this.callback = callback; observer = this; }
    observe(options) { this.options = options; }
    takeRecords() { return [{ name: 'late', startTime: 30 }]; }
  }
  const watcher = watchRequests(Observer);
  assert.deepEqual(observer.options, { type: 'resource', buffered: true });
  observer.callback({ getEntries: () => [{ name: 'early', startTime: 10 }] });
  watcher.flush();
  assert.deepEqual(watcher.since(20).map((e) => e.name), ['late']);
  assert.equal(watchRequests(undefined).supported, false);
});
