// SPDX-License-Identifier: MIT
// Guards the landing page against presenting the keyword demo as live model
// inference, and against copy that contradicts the library's real API.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, '..', 'index.html'), 'utf8');

function extractFunction(source, name) {
  const start = source.indexOf(`function ${name}(`);
  assert.ok(start >= 0, `function ${name} not found in index.html`);
  let depth = 0;
  for (let i = source.indexOf('{', start); i < source.length; i++) {
    if (source[i] === '{') depth++;
    else if (source[i] === '}' && --depth === 0) return source.slice(start, i + 1);
  }
  throw new Error(`unterminated function ${name}`);
}

function runDemo(text) {
  const calls = [];
  const context = { calls, Math };
  vm.createContext(context);
  vm.runInContext(
    `${extractFunction(html, 'analyze')}
     function updateUI(label, conf, color) { calls.push([label, Math.round(conf * 100)]); }
     analyze(${JSON.stringify(text)});`,
    context,
  );
  return JSON.stringify(calls);
}

test('sentiment demo output is deterministic (no random jitter shown as a score)', () => {
  for (const text of ['this is good', 'terrible service', 'a sentence', 'great but bad']) {
    const first = runDemo(text);
    for (let i = 0; i < 20; i++) assert.equal(runDemo(text), first, text);
  }
});

test('sentiment demo is labelled as simulated, not live on-device inference', () => {
  assert.doesNotMatch(html, /Live Sentiment Analysis/);
  const label = html.match(/<span class="demo-label">([^<]*)<\/span>\s*<input[^>]*id="sentiment-input"/);
  assert.ok(label, 'demo label not found');
  assert.match(label[1], /simulated/i);
});

test('page copy does not deny the text-generation API that the library exports', () => {
  assert.doesNotMatch(html, /no text-generation/i);
});

test('blog does not deny the generation API or present 0 ms as a latency', () => {
  const blog = readFileSync(join(here, '..', 'blog', 'index.html'), 'utf8');
  assert.doesNotMatch(blog, /no token-streaming or text-generation API/);
  assert.doesNotMatch(blog, /There is no \.chat\(\)/);
  assert.doesNotMatch(blog, /0ms \(Local\)/);
});

test('cost comparison and footer are not presented as measurements', () => {
  assert.match(html, /Illustrative estimate/);
  assert.doesNotMatch(html, /Zero latency/i);
  assert.doesNotMatch(html, /WebGPU Engine Live/);
});
