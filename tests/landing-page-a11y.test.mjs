// SPDX-License-Identifier: MIT
// Keyboard access for the FAQ and prefers-reduced-motion handling on the
// landing page. Runs the page's inline script in a VM with stubbed DOM/GSAP.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, '..', 'index.html'), 'utf8');
const mainScript = html.slice(html.lastIndexOf('<script>') + '<script>'.length, html.lastIndexOf('</script>'));

const stub = new Proxy(function () {}, {
  get: (_t, key) => (key === Symbol.toPrimitive ? () => '' : key === 'then' ? undefined : stub),
  apply: () => stub,
  construct: () => stub,
  set: () => true,
});

function runPage({ reduce }) {
  const calls = { fromTo: 0, raf: 0 };
  const gsap = {
    registerPlugin() {},
    fromTo() { calls.fromTo++; },
    to() {},
    set() {},
    utils: { toArray: () => [stub, stub] },
  };
  const window = {
    innerWidth: 800,
    innerHeight: 600,
    addEventListener() {},
    matchMedia: (query) => ({ matches: reduce && /prefers-reduced-motion:\s*reduce/.test(query) }),
    requestAnimationFrame: () => { calls.raf++; },
  };
  const context = {
    gsap,
    ScrollTrigger: { create() {} },
    window,
    requestAnimationFrame: window.requestAnimationFrame,
    document: { getElementById: () => stub, querySelector: () => stub, querySelectorAll: () => [] },
    navigator: {},
    setTimeout: () => 0,
    setInterval: () => 0,
    clearTimeout() {},
    Math,
  };
  vm.createContext(context);
  vm.runInContext(mainScript, context);
  return calls;
}

test('page animates normally when reduced motion is not requested', () => {
  const calls = runPage({ reduce: false });
  assert.ok(calls.fromTo > 0, 'expected GSAP reveal tweens');
  assert.ok(calls.raf > 0, 'expected the particle animation loop');
});

test('page skips reveal tweens and the particle loop under prefers-reduced-motion', () => {
  const calls = runPage({ reduce: true });
  assert.equal(calls.fromTo, 0);
  assert.equal(calls.raf, 0);
  assert.match(html, /@media \(prefers-reduced-motion: reduce\)/);
});

test('FAQ questions are keyboard-operable buttons with aria-expanded', () => {
  const questions = [...html.matchAll(/<div class="faq-q"([^>]*)>/g)];
  assert.ok(questions.length >= 3);
  for (const [, attrs] of questions) {
    assert.match(attrs, /role="button"/);
    assert.match(attrs, /tabindex="0"/);
    assert.match(attrs, /aria-expanded="false"/);
    assert.match(attrs, /onkeydown="faqKey\(event, this\)"/);
  }

  const context = {};
  vm.createContext(context);
  const fn = (name) => {
    const start = mainScript.indexOf(`function ${name}(`);
    let depth = 0;
    for (let i = mainScript.indexOf('{', start); ; i++) {
      if (mainScript[i] === '{') depth++;
      else if (mainScript[i] === '}' && --depth === 0) return mainScript.slice(start, i + 1);
    }
  };
  vm.runInContext(`${fn('toggleFaq')}\n${fn('faqKey')}`, context);

  const attrs = { 'aria-expanded': 'false' };
  const el = {
    nextElementSibling: { style: { display: 'none' } },
    querySelector: () => ({ innerText: '+' }),
    setAttribute: (k, v) => { attrs[k] = v; },
    getAttribute: (k) => attrs[k],
  };
  let prevented = 0;
  context.faqKey({ key: 'Enter', preventDefault: () => prevented++ }, el);
  assert.equal(attrs['aria-expanded'], 'true');
  assert.equal(el.nextElementSibling.style.display, 'block');
  context.faqKey({ key: ' ', preventDefault: () => prevented++ }, el);
  assert.equal(attrs['aria-expanded'], 'false');
  context.faqKey({ key: 'a', preventDefault: () => prevented++ }, el);
  assert.equal(attrs['aria-expanded'], 'false');
  assert.equal(prevented, 2);
});
