// SPDX-License-Identifier: MIT
// Runs the public load/embed path against real ONNX Runtime with a synthetic
// model that has all-MiniLM-L6-v2's exact input and output signature. Before
// these fixes the library could not load that model's tokenizer.json, sent
// int32 where the model declares int64, and downloaded the tokenizer again on
// every visit.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { EdgeInfer, ModelCache, RuntimeManager } from '../dist/index.mjs';
import { embeddingTable, miniLmTokenizerJson, syntheticMiniLmOnnx } from './fixtures/synthetic-minilm.mjs';

const vocab = { hello: 104, world: 105, '.': 106 };
const vocabSize = 107;
const MODEL = 'https://models.invalid/model_quantized.onnx';
const TOKENIZER = 'https://models.invalid/tokenizer.json';

function serve(t, { failCache = false } = {}) {
  const requested = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    requested.push(String(url));
    return String(url) === MODEL
      ? new Response(syntheticMiniLmOnnx({ vocabSize }), { headers: { 'content-type': 'application/octet-stream' } })
      : Response.json(miniLmTokenizerJson(vocab));
  });
  const original = Object.getOwnPropertyDescriptor(globalThis, 'caches');
  const stored = new Map();
  Object.defineProperty(globalThis, 'caches', {
    configurable: true,
    value: {
      open: async () => {
        if (failCache === 'open') throw new DOMException('The operation is insecure.', 'SecurityError');
        return {
          match: async (url) => stored.get(url)?.clone(),
          put: async (url, response) => {
            if (failCache === 'put') throw new DOMException('Quota exceeded', 'QuotaExceededError');
            stored.set(url, response);
          },
        };
      },
    },
  });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'caches', original);
    else delete globalThis.caches;
  });
  return { requested, stored };
}

const load = (options = {}) => EdgeInfer.load(MODEL, { tokenizerUrl: TOKENIZER, executionProviders: ['wasm'], ...options });

function expectedMean(ids, hidden = 384) {
  const table = embeddingTable(vocabSize, hidden);
  const mean = new Float32Array(hidden);
  for (const id of ids) for (let d = 0; d < hidden; d++) mean[d] += table[id * hidden + d] / ids.length;
  const norm = Math.hypot(...mean);
  return mean.map((v) => v / norm);
}

describe('all-MiniLM-L6-v2 signature on real ONNX Runtime (synthetic weights)', () => {
  test('int64 inputs, zero token types, masked mean pooling and L2 norm', async (t) => {
    serve(t);
    const model = await load();
    t.after(() => model.dispose());
    assert.deepEqual([...model.inputNames].sort(), ['attention_mask', 'input_ids', 'token_type_ids']);
    assert.deepEqual([...model.outputNames], ['last_hidden_state']);
    assert.equal(model.executionProvider, 'wasm');
    assert.deepEqual(model.providerFailures, []);

    const actual = await model.embed('Hello world.');
    const expected = expectedMean([101, 104, 105, 106, 102]);
    assert.equal(actual.length, 384);
    assert.ok(Math.abs(Math.hypot(...actual) - 1) < 1e-5, 'unit length');
    const cosine = actual.reduce((sum, v, i) => sum + v * expected[i], 0);
    // The graph really quantizes to 8 bits, so allow its rounding error.
    assert.ok(cosine > 0.9999, `cosine with the hand-computed mean is ${cosine}`);
  });

  test('a second load needs no network for the model or the tokenizer', async (t) => {
    const { requested } = serve(t);
    (await load()).dispose();
    assert.deepEqual(requested, [MODEL, TOKENIZER]);
    const reports = [];
    const offline = await load({ onProgress: (p) => reports.push(p) });
    t.after(() => offline.dispose());
    assert.equal(requested.length, 2, 'the second load must be served from the cache');
    assert.deepEqual(reports.map((r) => [r.url, r.fromCache, r.done]), [[MODEL, true, true], [TOKENIZER, true, true]]);
  });

  for (const failCache of ['open', 'put']) {
    test(`a browser that refuses cache ${failCache}() still gets a working model`, async (t) => {
      serve(t, { failCache });
      const model = await load();
      t.after(() => model.dispose());
      assert.equal((await model.embed('hello')).length, 384);
    });
  }

  test('embed() calls started together never overlap inside ONNX Runtime', async (t) => {
    let active = 0, peak = 0;
    const mockSession = {
      inputNames: ['input_ids', 'attention_mask'],
      outputNames: ['out'],
      inputMetadata: [{ name: 'input_ids', type: 'int64' }, { name: 'attention_mask', type: 'int64' }],
      async run(feeds) {
        assert.equal(feeds.input_ids.type, 'int64');
        assert.equal(feeds.attention_mask.type, 'int64');
        peak = Math.max(peak, ++active);
        await new Promise((resolve) => setTimeout(resolve, 2));
        active--;
        if (feeds.input_ids.dims[1] === 2) throw new Error('mock run failure');
        return { out: { type: 'float32', dims: [1, 2], data: new Float32Array([3, 4]) } };
      },
      async release() {},
    };
    t.mock.method(RuntimeManager, 'createSession', async () => ({ session: mockSession, provider: 'webgpu', failures: [] }));
    const model = await EdgeInfer.fromBuffer(new ArrayBuffer(0), { tokenizerConfig: { vocab } });
    const results = await Promise.allSettled([model.embed('hello'), model.embed(''), model.embed('world')]);
    assert.equal(peak, 1);
    assert.deepEqual(results.map((r) => r.status), ['fulfilled', 'rejected', 'fulfilled'], 'one failure must not block the queue');
  });
});

describe('RuntimeManager.createSession', () => {
  test('says why a preferred provider was skipped', async (t) => {
    t.mock.method(console, 'warn', () => {});
    const { session, provider, failures } = await RuntimeManager.createSession(
      syntheticMiniLmOnnx({ vocabSize, hidden: 4 }), ['webgpu', 'wasm']);
    t.after(() => session.release());
    assert.equal(provider, 'wasm');
    assert.equal(failures.length, 1);
    assert.equal(failures[0].provider, 'webgpu');
    assert.match(failures[0].message, /webgpu/i);
  });
});

describe('download progress', () => {
  test('reports growing byte counts, the declared total, and completion', async (t) => {
    const { stored } = serve(t);
    t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
      start(controller) {
        for (const size of [3, 4, 5]) controller.enqueue(new Uint8Array(size).fill(size));
        controller.close();
      },
    }), { headers: { 'content-length': '12' } }));
    const reports = [];
    const buffer = await new ModelCache().getModel(MODEL, false, { onProgress: (p) => reports.push(p) });
    assert.deepEqual([...new Uint8Array(buffer)], [3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5]);
    assert.deepEqual(reports.map((r) => r.loaded), [0, 3, 7, 12, 12]);
    assert.ok(reports.every((r) => r.total === 12 && r.fromCache === false));
    assert.deepEqual(reports.map((r) => r.done), [false, false, false, false, true]);
    assert.equal((await stored.get(MODEL).arrayBuffer()).byteLength, 12);
  });

  test('stops quoting a compressed Content-Length once the decoded bytes pass it', async (t) => {
    serve(t);
    t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array(50), { headers: { 'content-length': '10' } }));
    const reports = [];
    await new ModelCache().getModel(MODEL, false, { onProgress: (p) => reports.push(p) });
    assert.ok(reports.every((r) => r.total === undefined || r.total >= r.loaded));
    assert.equal(reports.at(-1).total, 50);
  });
});
