// SPDX-License-Identifier: MIT
// Page behaviour. All model work goes through EdgeInfer's public API, see
// engine.mjs and core.mjs.
import { EXAMPLES, PASSAGES } from './passages.mjs';
import {
  MAX_PASSAGES, buildIndex, embeddingText, formatBytes, formatMs, median, rank, sharedWords, splitPassages,
} from './core.mjs';
import { MODEL_CACHE, StepError, loadEngine, ortBaseFrom, saveForOffline, watchRequests } from './engine.mjs';

const TOP = 5;
const BACKEND_NAMES = { webgpu: 'WebGPU', wasm: 'WebAssembly (CPU)' };

/** Everything the page takes from the browser, so tests can stand in for it. */
function browser() {
  return {
    document,
    performance,
    PerformanceObserver: globalThis.PerformanceObserver,
    serviceWorker: globalThis.navigator?.serviceWorker,
    caches: globalThis.caches,
    reload: () => location.reload(),
    importOrt: () => import('onnxruntime-web'),
    importLibrary: () => import('../dist/index.mjs'),
    ortBase: ortBaseFrom(document.querySelector('script[type="importmap"]').textContent),
  };
}

export function startDemo(env = browser()) {
  const { document, performance } = env;
  const $ = (id) => document.getElementById(id);
  const now = () => performance.now();
  const pause = () => new Promise((resolve) => setTimeout(resolve));
  const put = (id, text) => { $(id).textContent = text; };
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };

  let engine = null; // What loadEngine() returned.
  let corpus = null; // { entries, index } that searches run against.
  let builtIn = null; // The same for the built-in notes, so going back is instant.
  let loading = null; // AbortController of the running load.
  let loadedAt = Infinity;
  let latestSearch = 0;
  let latestCorpus = 0;
  let mustReload = false;
  const embedTimes = new Map(); // provider -> milliseconds of each query

  const requests = watchRequests(env.PerformanceObserver, () => showRequests());

  // ---- Readings -----------------------------------------------------------

  function showRequests() {
    if (!requests.supported) return put('r-requests', 'This browser cannot report it');
    if (loadedAt === Infinity) return put('r-requests', '–');
    const late = requests.since(loadedAt);
    put('r-requests', String(late.length));
    $('request-log').replaceChildren(...late.map((entry) => make('li', '', entry.name)));
    $('request-log').hidden = late.length === 0;
  }

  function showTimes() {
    const lines = [...embedTimes].map(([provider, times]) =>
      `${formatMs(median(times))} on ${BACKEND_NAMES[provider] ?? provider} (${times.length} ${times.length === 1 ? 'question' : 'questions'})`);
    put('r-median', lines.join('; ') || '–');
  }

  function showEngineBytes() {
    const files = requests.entries.filter((entry) => entry.name.startsWith(env.ortBase ?? '\u0000'));
    const network = files.reduce((sum, entry) => sum + (entry.transferSize || 0), 0);
    const size = files.reduce((sum, entry) => sum + (entry.encodedBodySize || 0), 0);
    if (network > 0) put('r-engine', `${formatBytes(network)} downloaded from cdn.jsdelivr.net`);
    else if (size > 0) put('r-engine', `0 downloaded; ${formatBytes(size)} from this browser's cache`);
    else put('r-engine', 'The browser did not report a size');
  }

  function showSelfTest({ rows, pass }) {
    $('selftest').replaceChildren(...rows.map((row) => {
      const line = make('tr');
      const pair = make('th', '', `${row.first} / ${row.second}`);
      pair.setAttribute('scope', 'row');
      const sign = row.difference >= 0 ? '+' : '−';
      line.append(
        pair,
        make('td', '', row.published.toFixed(4)),
        make('td', '', row.measured.toFixed(4)),
        make('td', row.pass ? '' : 'bad', `${sign}${Math.abs(row.difference).toFixed(4)}`),
      );
      return line;
    }));
    $('verdict').className = pass ? 'verdict good' : 'verdict bad';
    put('verdict', pass
      ? 'Pass: every pair is within 0.08 of the published value.'
      : 'Fail: at least one pair is more than 0.08 away from the published value. Do not trust the ranking on this device.');
  }

  /** Embed one question, timing only the library call. */
  async function embedQuestion(question) {
    const start = now();
    const vector = await engine.model.embed(question);
    const ms = now() - start;
    if (!embedTimes.has(engine.provider)) embedTimes.set(engine.provider, []);
    embedTimes.get(engine.provider).push(ms);
    return { vector, ms };
  }

  /** How often the passage a person would pick comes first, for the example questions. */
  async function scoreExamples() {
    let first = 0;
    const missed = [];
    for (const { question, answer } of EXAMPLES) {
      const { vector } = await embedQuestion(question);
      const place = rank(builtIn.index, builtIn.entries, vector).findIndex(({ entry }) => entry.id === answer) + 1;
      if (place === 1) first++;
      else missed.push(`"${question}" put it at number ${place}`);
      await pause();
    }
    put('r-examples', `${first} of ${EXAMPLES.length} example questions put the intended note first${missed.length ? `; ${missed.join('; ')}` : ''}`);
    showTimes();
  }

  // ---- Search -------------------------------------------------------------

  function showResults(question, ranked, count) {
    $('results').replaceChildren(...ranked.slice(0, count).map(({ entry, score }, i) => {
      const item = make('li', i === 0 ? 'hit first' : 'hit');
      const head = make('div', 'hit-head');
      head.append(make('span', 'score', score.toFixed(3)));
      if (entry.title) head.append(make('strong', 'hit-title', entry.title));
      const shared = sharedWords(question, embeddingText(entry));
      item.append(head, make('p', 'hit-text', entry.text), make('p', 'overlap', shared.length
        ? `Words in common with your question: ${shared.join(', ')}`
        : 'No words in common with your question'));
      return item;
    }));
    const more = $('more');
    more.hidden = ranked.length <= count;
    more.textContent = `Show all ${ranked.length} passages`;
    more.onclick = () => {
      showResults(question, ranked, ranked.length);
      $('results').focus();
    };
  }

  function showScale(ranked) {
    // One tick per passage on a line from -0.2 to 1.
    $('scale').replaceChildren(...ranked.map(({ score }, i) => {
      const tick = make('i', i === 0 ? 'first' : i < TOP ? 'top' : '');
      tick.style.setProperty('left', `${Math.min(100, Math.max(0, ((score + 0.2) / 1.2) * 100)).toFixed(2)}%`);
      return tick;
    }));
    $('scale-box').hidden = false;
  }

  async function search() {
    const question = $('query').value.trim();
    if (!engine || !corpus) return;
    if (!question) return put('summary', 'Type a question first.');
    const run = ++latestSearch;
    const { entries, index } = corpus;
    try {
      const { vector, ms } = await embedQuestion(question);
      if (run !== latestSearch) return; // A newer search has started.
      const start = now();
      const ranked = rank(index, entries, vector);
      const scan = now() - start;
      const worst = ranked[ranked.length - 1].score;
      put('summary', `${ranked.length} passages ranked. Scores run from ${worst.toFixed(3)} to ${ranked[0].score.toFixed(3)}.`);
      showScale(ranked);
      showResults(question, ranked, TOP);
      put('r-query', `${formatMs(ms)} to embed, ${formatMs(scan)} to compare with ${ranked.length} passages`);
      showTimes();
      requests.flush?.();
      showRequests();
    } catch (error) {
      showError(new StepError('Searching', error));
    }
  }

  async function indexEntries(entries, onProgress) {
    const run = ++latestCorpus;
    const start = now();
    const embeddings = [];
    for (const entry of entries) {
      embeddings.push(await engine.model.embed(embeddingText(entry)));
      if (run !== latestCorpus) return null; // Replaced by a newer text.
      if (embeddings.length % 5 === 0) {
        onProgress(embeddings.length, entries.length);
        await pause();
      }
    }
    const index = await buildIndex(engine.library, entries, embeddings);
    put('r-index', `${entries.length} passages in ${formatMs(now() - start)}`);
    return { entries, index };
  }

  async function useOwnText() {
    const passages = splitPassages($('own-text').value);
    if (passages.length === 0) return put('own-status', 'Paste some text first.');
    const kept = passages.slice(0, MAX_PASSAGES).map((text, i) => ({ id: `own-${i}`, title: '', text }));
    $('use-own').disabled = true;
    try {
      const next = await indexEntries(kept, (done, total) => put('own-status', `Reading passage ${done} of ${total}`));
      if (!next) return;
      corpus = next;
      put('own-status', `Your text is now ${kept.length} ${kept.length === 1 ? 'passage' : 'passages'}, held in this tab only.${
        passages.length > kept.length ? ` The last ${passages.length - kept.length} were left out: this demo stops at ${MAX_PASSAGES}.` : ''}`);
      put('source', 'your text');
      $('use-built-in').hidden = false;
      $('examples-box').hidden = true;
      clearResults();
      $('query').value = '';
      $('query').focus();
    } catch (error) {
      showError(new StepError('Reading your text', error));
    } finally {
      $('use-own').disabled = false;
    }
  }

  function useBuiltIn() {
    latestCorpus++;
    corpus = builtIn;
    put('source', `${PASSAGES.length} built-in notes`);
    put('own-status', '');
    $('use-built-in').hidden = true;
    $('examples-box').hidden = false;
    clearResults();
    $('query').focus();
  }

  function clearResults() {
    latestSearch++;
    $('results').replaceChildren();
    $('scale-box').hidden = true;
    $('more').hidden = true;
    put('summary', '');
  }

  // ---- Loading ------------------------------------------------------------

  function showError(error) {
    const step = error instanceof StepError ? error.step : 'Something failed';
    put('error-step', step);
    const { name } = error.cause ?? error;
    put('error-message', `${name && name !== 'Error' ? `${name}: ` : ''}${error.message}`);
    put('error-hint', error.hint ?? '');
    $('error').hidden = false;
  }

  function setReady(ready) {
    for (const id of ['query', 'search', 'own-text', 'use-own']) $(id).disabled = !ready;
    for (const button of $('examples').children) button.disabled = !ready;
  }

  function showDownload({ url, loaded, total, fromCache, done }) {
    const what = url.endsWith('.onnx') ? 'Model' : 'Tokenizer';
    const bar = $('progress');
    if (total && !fromCache) {
      bar.max = total;
      bar.value = loaded;
    } else {
      bar.removeAttribute('value'); // Unknown length.
    }
    put('progress-text', fromCache
      ? `${what}: ${formatBytes(loaded)} from this browser's cache`
      : `${what}: ${formatBytes(loaded)}${total && !done ? ` of ${formatBytes(total)}` : ''} downloaded`);
  }

  async function load() {
    if (mustReload) return env.reload();
    if (loading) return;
    loading = new AbortController();
    const start = now();
    loadedAt = Infinity;
    showRequests();
    $('error').hidden = true;
    $('load').disabled = true;
    $('backend').disabled = true;
    $('cancel').hidden = false;
    $('progress-box').hidden = false;
    $('progress').removeAttribute('value');
    put('progress-text', '');
    setReady(false);
    latestCorpus++;
    clearResults();

    try {
      const previous = engine;
      engine = null;
      previous?.model.dispose();

      const next = await loadEngine({
        importOrt: env.importOrt,
        importLibrary: env.importLibrary,
        ortBase: env.ortBase,
        backend: $('backend').value,
        signal: loading.signal,
        onStep: (text) => put('status', `${text}…`),
        onProgress: showDownload,
      });
      engine = next;
      $('cancel').hidden = true;
      $('progress').removeAttribute('value');

      put('status', 'Reading the built-in notes…');
      builtIn = await indexEntries(PASSAGES, (done, total) => put('progress-text', `${done} of ${total} passages`));
      corpus = builtIn;
      put('source', `${PASSAGES.length} built-in notes`);
      $('use-built-in').hidden = true;
      $('examples-box').hidden = false;
      put('own-status', '');

      showSelfTest(engine.selfTest);
      put('r-backend', BACKEND_NAMES[engine.provider] ?? engine.provider);
      const { loaded, fromCache } = engine.modelFile;
      put('r-model', fromCache
        ? `0 downloaded; ${formatBytes(loaded)} (${loaded.toLocaleString('en')} bytes) from this browser's cache`
        : `${formatBytes(loaded)} (${loaded.toLocaleString('en')} bytes) downloaded from huggingface.co`);
      const notes = engine.failures.map(({ provider, message }) => `${BACKEND_NAMES[provider] ?? provider} was tried and not used: ${message}`);
      if (engine.provider === 'webgpu') {
        notes.push('ONNX Runtime has no WebGPU version of this 8-bit model\'s integer matrix multiplication, so it runs those steps on the CPU and the rest on the GPU. WebAssembly alone may be faster for a model this small; load again with it to compare.');
      }
      put('backend-note', notes.join(' '));

      put('r-load', formatMs(now() - start));
      put('status', `Ready on ${BACKEND_NAMES[engine.provider] ?? engine.provider}. ${engine.selfTest.pass ? 'Self-test passed.' : 'Self-test failed, see "Check it yourself".'}`);
      $('load').textContent = 'Load again';
      $('load').className = 'quiet';
      $('progress-box').hidden = true;
      setReady(true);
      $('query').value = EXAMPLES[0].question;
      // The load button lost focus when it was disabled. Continue in the search
      // box, unless the visitor has moved on to something else.
      if ((document.activeElement ?? document.body) === document.body) $('query').focus({ preventScroll: true });
      await search();
      await scoreExamples();
    } catch (error) {
      if (error?.name === 'AbortError') {
        put('status', 'Cancelled. An unfinished download is not kept.');
      } else {
        put('status', 'Loading stopped.');
        showError(error);
        engine = null;
        setReady(false);
        // ONNX Runtime cannot be started twice on one page after a failed start.
        mustReload = true;
        $('load').textContent = 'Reload the page to try again';
      }
    } finally {
      loading = null;
      $('load').disabled = false;
      $('backend').disabled = mustReload;
      $('cancel').hidden = true;
      $('progress-box').hidden = true;
    }
    if (engine) await finishLoading(engine);
  }

  /** Search already works. Save the page for offline use, then start counting requests. */
  async function finishLoading(loaded) {
    put('r-offline', 'Saving the page and engine files. The service worker fetches these.');
    const offline = await saveForOffline(env.serviceWorker, env.ortBase);
    if (engine !== loaded) return; // Loaded again meanwhile; that run finishes the job.
    put('r-offline', offline.detail);
    $('forget').hidden = false;
    requests.flush?.();
    showEngineBytes();
    loadedAt = now();
    showRequests();
  }

  async function forget() {
    try {
      for (const name of [MODEL_CACHE, 'edgeinfer-demo-shell']) await env.caches?.delete(name);
      for (const registration of await (env.serviceWorker?.getRegistrations?.() ?? [])) {
        if (registration.scope.endsWith('/demo/')) await registration.unregister();
      }
      put('r-offline', 'Deleted. The next visit downloads everything again.');
      $('forget').hidden = true;
    } catch (error) {
      showError(new StepError('Deleting the saved files', error));
    }
  }

  // ---- Wiring -------------------------------------------------------------

  $('load').addEventListener('click', load);
  $('cancel').addEventListener('click', () => loading?.abort());
  $('forget').addEventListener('click', forget);
  $('use-own').addEventListener('click', useOwnText);
  $('use-built-in').addEventListener('click', useBuiltIn);
  $('search-form').addEventListener('submit', (event) => {
    event.preventDefault();
    return search();
  });
  $('examples').replaceChildren(...EXAMPLES.map(({ question }) => {
    const button = make('button', 'example', question);
    button.type = 'button';
    button.addEventListener('click', () => {
      $('query').value = question;
      return search();
    });
    return button;
  }));
  $('all-passages').replaceChildren(...PASSAGES.map(({ title, text }) => {
    const item = make('li');
    item.append(make('strong', '', title), make('span', '', ` ${text}`));
    return item;
  }));
  setReady(false);
  $('load').disabled = false;
}
