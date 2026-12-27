// SPDX-License-Identifier: MIT
// Runs the first code block of the README against the built library and real
// ONNX Runtime. The model is the synthetic stand-in, so this proves that the
// calls exist and fit together, not which passage wins.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as library from '../dist/index.mjs';
import { miniLmTokenizerJson, syntheticMiniLmOnnx, vocabularyFor } from './fixtures/synthetic-minilm.mjs';

const readme = readFileSync(new URL('../README.md', import.meta.url), 'utf8');
const snippet = readme.match(/```js\n([\s\S]*?)```/)[1];

test('the README starts with the demo link and a snippet that runs as written', async (t) => {
  assert.ok(readme.indexOf('https://itsoumya-d.github.io/edgeinfer/demo/') < readme.indexOf('```js'));

  const [, names] = snippet.match(/^import \{ ([^}]+) \} from 'edgeinfer';/);
  const vocab = vocabularyFor([snippet]);
  const requested = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    requested.push(url);
    return url.endsWith('.onnx')
      ? new Response(syntheticMiniLmOnnx({ vocabSize: 104 + Object.keys(vocab).length }))
      : Response.json(miniLmTokenizerJson(vocab));
  });
  const printed = [];
  const AsyncFunction = (async () => {}).constructor;
  await new AsyncFunction('console', ...names.split(', '), snippet.replace(/^import .*$/m, ''))(
    { log: (...args) => printed.push(...args) }, ...names.split(', ').map((name) => library[name]));

  const files = 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main';
  assert.deepEqual(requested, [`${files}/onnx/model_quantized.onnx`, `${files}/tokenizer.json`]);
  const [results, provider] = printed;
  assert.equal(results.length, 1);
  assert.ok(Number.isFinite(results[0].score) && typeof results[0].text === 'string');
  assert.equal(provider, 'wasm');
});
