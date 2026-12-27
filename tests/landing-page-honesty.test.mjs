// SPDX-License-Identifier: MIT
// Guards the landing page against bringing back a fake "live" demo, and against
// copy that contradicts the library's real API.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, '..', 'index.html'), 'utf8');

test('the keyword-matching sentiment demo is gone', () => {
  assert.doesNotMatch(html, /sentiment-input|positiveWords|function analyze\(/);
  assert.doesNotMatch(html, /simulated (sentiment )?demo/i);
});

test('the live demo it links to exists and runs a real model', () => {
  const box = html.match(/<div class="demo-box[\s\S]*?<\/div>/)?.[0];
  assert.ok(box, 'demo section not found');
  assert.match(box, /<a href="\.\/demo\/"/);
  assert.match(box, /when you press its button/);
  assert.ok(existsSync(join(here, '..', 'demo', 'index.html')));
  const engine = readFileSync(join(here, '..', 'demo', 'engine.mjs'), 'utf8');
  assert.match(engine, /EdgeInfer\.load\(MODEL_URL/);
});

test('the hard-coded chat mock-up still says that no model runs on this page', () => {
  assert.match(html, /Illustration only[^<]*no model runs on this page/);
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
