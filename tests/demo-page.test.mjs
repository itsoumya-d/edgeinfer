// SPDX-License-Identifier: MIT
// Runs demo/ in Node: the real page code, the real library build and, where it
// says "synthetic model", the real ONNX Runtime with made-up weights. Tests that
// say "mock session" replace ONNX Runtime. No test here downloads the real model
// or uses a real browser.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { FakeDocument } from './fixtures/fake-dom.mjs';
import { miniLmTokenizerJson, syntheticMiniLmOnnx, vocabularyFor } from './fixtures/synthetic-minilm.mjs';
import { startDemo } from '../demo/app.mjs';
import { SELF_TEST } from '../demo/core.mjs';
import { MODEL_URL, TOKENIZER_URL, ortBaseFrom } from '../demo/engine.mjs';
import { EXAMPLES, PASSAGES } from '../demo/passages.mjs';
import { RuntimeManager } from '../dist/index.mjs';

const root = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');
const html = read('demo/index.html');
const importMap = html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1];

const texts = [...PASSAGES.flatMap((p) => [p.title, p.text]), ...EXAMPLES.map((e) => e.question), ...SELF_TEST.sentences];
const vocab = vocabularyFor(texts);
const vocabSize = 104 + Object.keys(vocab).length;

/** A page with everything the browser would provide, and a record of what it asked for. */
function openPage(t, overrides = {}) {
  const asked = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    asked.push(String(url));
    if (String(url) === MODEL_URL) return new Response(syntheticMiniLmOnnx({ vocabSize }));
    if (String(url) === TOKENIZER_URL) return Response.json(miniLmTokenizerJson(vocab));
    throw new TypeError(`Failed to fetch ${url}`);
  });

  const stored = new Map();
  const caches = {
    open: async () => ({
      match: async (url) => stored.get(url)?.clone(),
      put: async (url, response) => { stored.set(url, response); },
    }),
    delete: async (name) => { asked.push(`delete ${name}`); stored.clear(); return true; },
  };
  const original = Object.getOwnPropertyDescriptor(globalThis, 'caches');
  Object.defineProperty(globalThis, 'caches', { configurable: true, value: caches });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'caches', original);
    else delete globalThis.caches;
  });

  const observers = [];
  class FakePerformanceObserver {
    constructor(callback) { this.callback = callback; observers.push(this); }
    observe(options) { this.options = options; }
    takeRecords() { return []; }
  }
  const document = new FakeDocument(html);
  const env = {
    document,
    performance: globalThis.performance,
    PerformanceObserver: FakePerformanceObserver,
    serviceWorker: undefined,
    caches,
    reload: () => asked.push('reload'),
    importOrt: () => { asked.push('import onnxruntime-web'); return import('onnxruntime-web'); },
    importLibrary: () => { asked.push('import edgeinfer'); return import('../dist/index.mjs'); },
    ortBase: null, // Node resolves its own ORT files; the browser base is tested below.
    ...overrides,
  };
  startDemo(env);
  const $ = (id) => document.getElementById(id);
  return {
    $, env, asked, stored, observers,
    text: (id) => $(id).textContent,
    /** Report a network request to the page, as the browser would. */
    request(name, startTime = performance.now(), extra = {}) {
      for (const observer of observers) observer.callback({ getEntries: () => [{ name, startTime, ...extra }] });
    },
  };
}

describe('demo/index.html', () => {
  test('pins onnxruntime-web to the exact version in package-lock.json', () => {
    const locked = JSON.parse(read('package-lock.json')).packages['node_modules/onnxruntime-web'].version;
    const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${locked}/dist/`;
    assert.equal(JSON.parse(importMap).imports['onnxruntime-web'], `${base}ort.bundle.min.mjs`);
    assert.equal(ortBaseFrom(importMap), base, 'wasmPaths must use the same folder');
  });

  test('the pinned build and the files saved for offline use exist in that version', () => {
    const names = read('demo/sw.js').match(/'(ort[\w.-]+)'/g).map((name) => name.slice(1, -1));
    assert.deepEqual(names, ['ort.bundle.min.mjs', 'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm']);
    for (const name of names) assert.ok(existsSync(new URL(`node_modules/onnxruntime-web/dist/${name}`, root)), name);
    const bundle = read('node_modules/onnxruntime-web/dist/ort.bundle.min.mjs');
    assert.ok(bundle.includes(names[1]) && bundle.includes(names[2]), 'the bundle must ask for exactly these engine files');
  });

  test('loads nothing from another site by itself: no fonts, analytics, images or scripts', () => {
    const loaded = [...html.matchAll(/<(?:script|img|iframe|source|video|audio)\b[^>]*\bsrc="([^"]+)"/g)].map((m) => m[1]);
    const links = [...html.matchAll(/<link\b[^>]*>/g)].map((m) => m[0]).filter((tag) => !/rel="canonical"/.test(tag));
    for (const url of [...loaded, ...links.map((tag) => tag.match(/href="([^"]+)"/)[1])]) assert.match(url, /^(\.\/|data:)/, url);
    assert.doesNotMatch(read('demo/demo.css'), /@import|url\(/);
  });

  test('every local file it names exists', () => {
    for (const name of ['demo.css', 'app.mjs', 'core.mjs', 'engine.mjs', 'passages.mjs', 'sw.js']) assert.ok(readdirSync(new URL('demo/', root)).includes(name), name);
    for (const [, path] of read('demo/sw.js').matchAll(/'(\.{1,2}\/[^']*)'/g)) assert.ok(existsSync(new URL(path, new URL('demo/', root))), path);
  });

  test('third-party code is imported only inside the load button\'s handlers', () => {
    for (const name of readdirSync(new URL('demo/', root)).filter((n) => n.endsWith('.mjs'))) {
      const source = read(`demo/${name}`);
      for (const [, from] of source.matchAll(/^import[^;]*?from '([^']+)'/gm)) assert.match(from, /^\.\/[a-z]+\.mjs$/, `${name} imports ${from}`);
      assert.doesNotMatch(source, /\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket/, name);
    }
    assert.deepEqual(read('demo/app.mjs').match(/\bimport\('[^']+'\)/g), ["import('onnxruntime-web')", "import('../dist/index.mjs')"]);
  });

  test('says how to use it without a mouse or sight', () => {
    assert.match(html, /<html lang="en">/);
    assert.match(html, /<label for="query">/);
    assert.match(html, /<label for="own-text">/);
    assert.match(html, /id="status" role="status"/);
    assert.match(html, /id="error"[^>]*role="alert"/);
    assert.equal(html.match(/<h1/g).length, 1);
  });
});

describe('before the button is pressed', () => {
  test('starting the page and trying to search fetches and imports nothing', async (t) => {
    const page = openPage(t);
    page.$('query').value = 'hello';
    await page.$('search-form').fire('submit');
    await page.$('search').fire('click');
    await page.$('use-own').fire('click');
    for (const button of page.$('examples').children) await button.fire('click');
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.deepEqual(page.asked, []);
    assert.equal(page.$('load').disabled, false);
    assert.equal(page.$('query').disabled, true);
    assert.equal(page.text('r-requests'), '–');
    assert.equal(page.$('all-passages').children.length, 40);
  });
});

describe('after the button is pressed (synthetic model on real ONNX Runtime)', () => {
  test('loads, searches, counts requests, takes pasted text and reuses the cache', async (t) => {
    const page = openPage(t);
    await page.$('load').fire('click');
    assert.equal(page.$('error').hidden, true, `${page.text('error-step')}: ${page.text('error-message')}`);
    assert.deepEqual(page.asked, ['import onnxruntime-web', 'import edgeinfer', MODEL_URL, TOKENIZER_URL]);
    assert.match(page.text('status'), /^Ready on WebAssembly \(CPU\)\./);
    assert.equal(page.text('r-backend'), 'WebAssembly (CPU)');
    assert.match(page.text('r-model'), /MB \([\d,]+ bytes\) downloaded from huggingface\.co$/);
    assert.match(page.text('r-index'), /^40 passages in /);
    assert.match(page.text('r-examples'), /^\d of 8 example questions/);
    assert.match(page.text('r-offline'), /no service worker/);

    // The weights are made up, so the self-test must notice and say so.
    assert.equal(page.$('selftest').children.length, 3);
    assert.match(page.text('verdict'), /^Fail/);
    assert.match(page.text('status'), /Self-test failed/);

    // The first example ran by itself.
    assert.equal(page.$('query').value, EXAMPLES[0].question);
    assert.equal(page.$('results').children.length, 5);
    assert.equal(page.$('scale').children.length, 40);
    assert.match(page.text('summary'), /^40 passages ranked\./);

    // A question that repeats a note word for word must find that note.
    const note = PASSAGES[20];
    page.$('query').value = `${note.title}. ${note.text}`;
    await page.$('search-form').fire('submit');
    assert.match(page.$('results').children[0].textContent, new RegExp(`^1\\.000 ${note.title}`));
    assert.match(page.$('results').children[0].textContent, /Words in common with your question/);
    await page.$('more').fire('click');
    assert.equal(page.$('results').children.length, 40);

    // Requests are counted from the moment loading finished.
    assert.equal(page.text('r-requests'), '0');
    page.request('https://cdn.jsdelivr.net/earlier', 1);
    assert.equal(page.text('r-requests'), '0');
    page.request('https://example.invalid/late');
    assert.equal(page.text('r-requests'), '1');
    assert.match(page.text('request-log'), /example\.invalid\/late/);
    assert.equal(page.$('request-log').hidden, false);

    // Pasted text replaces the notes, and no request carries it.
    const before = page.asked.length;
    page.$('own-text').value = 'The tablet will restart.\n\nWash wool in cool water.\n\nThe lift goes to every floor.';
    await page.$('use-own').fire('click');
    assert.match(page.text('own-status'), /^Your text is now 3 passages/);
    page.$('query').value = 'Wash wool in cool water.';
    await page.$('search-form').fire('submit');
    assert.equal(page.$('results').children.length, 3);
    assert.match(page.$('results').children[0].textContent, /^1\.000 .*Wash wool/);
    assert.equal(page.asked.length, before);
    await page.$('use-built-in').fire('click');
    assert.equal(page.text('source'), '40 built-in notes');

    // Loading again comes from EdgeInfer's cache.
    assert.equal(page.text('load'), 'Load again');
    page.$('backend').value = 'wasm';
    await page.$('load').fire('click');
    assert.deepEqual(page.asked.slice(before), ['import onnxruntime-web', 'import edgeinfer']);
    assert.match(page.text('r-model'), /^0 downloaded; .* from this browser's cache$/);
    assert.equal(page.text('r-requests'), '0');

    await page.$('forget').fire('click');
    assert.deepEqual(page.asked.slice(-2), ['delete edgeinfer-demo-models', 'delete edgeinfer-demo-shell']);
    assert.equal(page.stored.size, 0);
  });

  test('stops at 200 passages and says how many were left out', async (t) => {
    const page = openPage(t);
    await page.$('load').fire('click');
    page.$('own-text').value = Array.from({ length: 203 }, () => 'The lift goes to every floor.').join('\n\n');
    await page.$('use-own').fire('click');
    assert.match(page.text('own-status'), /^Your text is now 200 passages.*The last 3 were left out/);
  });
});

describe('when something goes wrong', () => {
  test('a refused download names the step and the reason, and offers a reload', async (t) => {
    const page = openPage(t);
    t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('Failed to fetch'); });
    await page.$('load').fire('click');
    assert.equal(page.$('error').hidden, false);
    assert.equal(page.text('error-step'), 'Downloading and starting the model');
    assert.equal(page.text('error-message'), 'TypeError: Failed to fetch');
    assert.match(page.text('error-hint'), /huggingface\.co/);
    assert.equal(page.text('load'), 'Reload the page to try again');
    await page.$('load').fire('click');
    assert.equal(page.asked.at(-1), 'reload');
  });

  test('an HTTP error is shown with its status', async (t) => {
    const page = openPage(t);
    t.mock.method(globalThis, 'fetch', async () => new Response('gone', { status: 503, statusText: 'Service Unavailable' }));
    await page.$('load').fire('click');
    assert.match(page.text('error-message'), /HTTP 503 Service Unavailable/);
  });

  test('a blocked CDN script is named', async (t) => {
    const page = openPage(t, { importOrt: async () => { throw new TypeError('Failed to fetch dynamically imported module'); } });
    await page.$('load').fire('click');
    assert.equal(page.text('error-step'), 'Loading ONNX Runtime Web');
    assert.match(page.text('error-hint'), /cdn\.jsdelivr\.net/);
  });

  test('cancelling stops the download without an error, and loading works afterwards', async (t) => {
    const page = openPage(t);
    const working = globalThis.fetch;
    t.mock.method(globalThis, 'fetch', (url, { signal }) => new Promise((_, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason));
      setTimeout(() => page.$('cancel').fire('click'));
    }));
    await page.$('load').fire('click');
    assert.match(page.text('status'), /^Cancelled/);
    assert.equal(page.$('error').hidden, true);
    assert.equal(page.stored.size, 0);
    globalThis.fetch = working;
    await page.$('load').fire('click');
    assert.match(page.text('status'), /^Ready/);
  });
});

describe('backend reporting (mock session)', () => {
  /** Vectors whose cosines are the published figures, so the self-test passes. */
  function mockSession({ failFirstRun = false } = {}) {
    const [ab, ac, bc] = SELF_TEST.pairs.map((p) => p.published);
    const by = Math.sqrt(1 - ab * ab);
    const cy = (bc - ab * ac) / by;
    const known = [[1, 0, 0], [ab, by, 0], [ac, cy, Math.sqrt(1 - ac * ac - cy * cy)]];
    const firstWord = SELF_TEST.sentences.map((s) => BigInt(vocab[s.toLowerCase().match(/[a-z]+/)[0]]));
    let runs = 0;
    return {
      inputNames: ['input_ids', 'attention_mask', 'token_type_ids'],
      outputNames: ['last_hidden_state'],
      inputMetadata: ['input_ids', 'attention_mask', 'token_type_ids'].map((name) => ({ name, type: 'int64' })),
      async run(feeds) {
        if (failFirstRun && runs++ === 0) throw new Error('mock GPU device lost');
        const which = firstWord.indexOf(feeds.input_ids.data[1]);
        const data = new Float32Array(384);
        data.set(known[Math.max(0, which)]);
        return { last_hidden_state: { type: 'float32', dims: [1, 384], data } };
      },
      async release() {},
    };
  }

  function withWebGPU(t, sessionOptions) {
    const created = [];
    t.mock.method(RuntimeManager, 'detectCapabilities', async () => ({ provider: 'webgpu', hasWebGPU: true }));
    t.mock.method(RuntimeManager, 'createSession', async (_, providers) => {
      created.push(providers);
      const provider = providers[0];
      return { session: mockSession(provider === 'webgpu' ? sessionOptions : {}), provider, failures: [] };
    });
    return created;
  }

  test('uses WebGPU when the library finds it, says so, and shows a passing self-test', async (t) => {
    const created = withWebGPU(t);
    const page = openPage(t);
    await page.$('load').fire('click');
    assert.equal(page.$('error').hidden, true, page.text('error-message'));
    assert.deepEqual(created, [['webgpu', 'wasm']]);
    assert.equal(page.text('r-backend'), 'WebGPU');
    assert.match(page.text('backend-note'), /runs those steps on the CPU/);
    assert.match(page.text('verdict'), /^Pass/);
    assert.match(page.text('status'), /^Ready on WebGPU\. Self-test passed\./);
  });

  test('the CPU-only choice never asks for a GPU', async (t) => {
    const created = withWebGPU(t);
    const page = openPage(t);
    page.$('backend').value = 'wasm';
    await page.$('load').fire('click');
    assert.deepEqual(created, [['wasm']]);
    assert.equal(RuntimeManager.detectCapabilities.mock.callCount(), 0);
    assert.equal(page.text('backend-note'), '');
  });

  test('a WebGPU session that fails its first run is replaced, and the page says why', async (t) => {
    const created = withWebGPU(t, { failFirstRun: true });
    const page = openPage(t);
    await page.$('load').fire('click');
    assert.deepEqual(created, [['webgpu', 'wasm'], ['wasm']]);
    assert.equal(page.text('r-backend'), 'WebAssembly (CPU)');
    assert.match(page.text('backend-note'), /WebGPU was tried and not used: the first run failed: mock GPU device lost/);
    assert.match(page.text('r-model'), /downloaded from huggingface\.co/, 'the retry read the cache, but this visit did download the file');
    assert.deepEqual(page.asked.filter((a) => a.startsWith('https:')), [MODEL_URL, TOKENIZER_URL]);
  });
});
