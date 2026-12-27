// SPDX-License-Identifier: MIT
// Loads ONNX Runtime Web, EdgeInfer and the model. Nothing in this file runs
// until the visitor presses the load button.
import { runSelfTest } from './core.mjs';

export const MODEL_REPO = 'Xenova/all-MiniLM-L6-v2';
export const MODEL_REVISION = 'main';
const hubFile = (path) => `https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/${path}`;
export const MODEL_URL = hubFile('onnx/model_quantized.onnx');
export const TOKENIZER_URL = hubFile('tokenizer.json');
export const MODEL_CACHE = 'edgeinfer-demo-models';

/** Which step failed, with the browser's or the library's own message kept intact. */
export class StepError extends Error {
  constructor(step, cause, hint = '') {
    super(cause?.message || String(cause), { cause });
    this.name = 'StepError';
    this.step = step;
    this.hint = hint;
  }
}

async function attempt(step, hint, run) {
  try {
    return await run();
  } catch (error) {
    if (error?.name === 'AbortError' || error instanceof StepError) throw error;
    throw new StepError(step, error, hint);
  }
}

/** Folder of the pinned onnxruntime-web build, taken from the page's import map. */
export function ortBaseFrom(importMapText) {
  const url = JSON.parse(importMapText).imports['onnxruntime-web'];
  return url.slice(0, url.lastIndexOf('/') + 1);
}

/**
 * @param {object} options
 * @param {() => Promise<object>} options.importOrt      resolves to onnxruntime-web
 * @param {() => Promise<object>} options.importLibrary  resolves to EdgeInfer's dist/index.mjs
 * @param {string|null} options.ortBase  folder that holds the ORT .wasm files
 * @param {'auto'|'wasm'} options.backend
 */
export async function loadEngine({ importOrt, importLibrary, ortBase, backend = 'auto', signal, onStep = () => {}, onProgress = () => {} }) {
  onStep('Loading ONNX Runtime Web and EdgeInfer');
  const ort = await attempt('Loading ONNX Runtime Web',
    'The script comes from cdn.jsdelivr.net. A content blocker, firewall or lost connection can stop it.', importOrt);
  const library = await attempt('Loading EdgeInfer', 'The script comes from this site, under dist/index.mjs.', importLibrary);

  if (ortBase) ort.env.wasm.wasmPaths = ortBase;
  // GitHub Pages sends no COOP/COEP headers, so there is no SharedArrayBuffer
  // and WebAssembly has to run on one thread.
  ort.env.wasm.numThreads = 1;

  const { EdgeInfer } = library;
  let providers = ['wasm'];
  if (backend === 'auto') {
    onStep('Checking for WebGPU');
    const capabilities = await attempt('Checking for WebGPU', '', () => EdgeInfer.getCapabilities());
    if (capabilities.hasWebGPU) providers = ['webgpu', 'wasm'];
  }

  const failures = [];
  const files = new Map();
  const load = (executionProviders) => attempt('Downloading and starting the model',
    'The model comes from huggingface.co and the WebAssembly engine from cdn.jsdelivr.net. '
    + 'A content blocker, firewall, lost connection or too little free memory can stop this step.',
    async () => {
      const model = await EdgeInfer.load(MODEL_URL, {
        tokenizerUrl: TOKENIZER_URL,
        cacheName: MODEL_CACHE,
        executionProviders,
        signal,
        downloadTimeoutMs: 20 * 60 * 1000,
        onProgress: (progress) => {
          // Keep the report of the real download when a later retry reads the cache.
          if (!files.get(progress.url)?.done) files.set(progress.url, progress);
          onProgress(progress);
          if (progress.done && progress.url === MODEL_URL) onStep('Starting the model');
        },
      });
      failures.push(...model.providerFailures);
      return model;
    });

  onStep('Downloading the model');
  let model = await load(providers);
  let selfTest;
  try {
    onStep('Running the self-test');
    selfTest = await attempt('Running the model for the first time', '', () => runSelfTest(library, model));
  } catch (error) {
    // A WebGPU session can be created and still fail when it first runs.
    if (model.executionProvider !== 'webgpu') throw error;
    failures.push({ provider: 'webgpu', message: `the first run failed: ${error.message}` });
    model.dispose();
    onStep('WebGPU failed on the first run, switching to WebAssembly');
    model = await load(['wasm']);
    selfTest = await attempt('Running the model for the first time', '', () => runSelfTest(library, model));
  }

  return {
    library,
    model,
    selfTest,
    failures,
    provider: model.executionProvider,
    modelFile: files.get(MODEL_URL),
    tokenizerFile: files.get(TOKENIZER_URL),
  };
}

/** Collects this page's resource entries, so requests after loading can be counted. */
export function watchRequests(Observer, onChange = () => {}) {
  const entries = [];
  if (typeof Observer !== 'function') return { supported: false, entries, since: () => [], flush() {} };
  const add = (list) => {
    entries.push(...list);
    if (list.length) onChange();
  };
  const observer = new Observer((list) => add(list.getEntries()));
  observer.observe({ type: 'resource', buffered: true });
  return {
    supported: true,
    entries,
    since: (time) => entries.filter((entry) => entry.startTime > time),
    /** Entries are delivered late; pick up any that are still waiting. */
    flush: () => add(observer.takeRecords()),
  };
}

/**
 * Keep the page itself and the engine for offline reloads. The model and its
 * tokenizer are already in EdgeInfer's own cache. Resolves to a sentence that
 * says what happened; it never rejects, because search works without it.
 */
export async function saveForOffline(serviceWorker, ortBase, timeoutMs = 60000) {
  if (!serviceWorker) return { ok: false, detail: 'This browser offers no service worker here, so a reload needs a connection.' };
  let timer;
  const late = new Error('saving the page took too long');
  try {
    const registration = await serviceWorker.register(`./sw.js?ort=${encodeURIComponent(ortBase)}`);
    const worker = registration.installing ?? registration.waiting ?? registration.active;
    await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(late), timeoutMs);
      const check = () => {
        if (worker.state === 'activated') resolve();
        else if (worker.state === 'redundant') reject(new Error('the browser could not save the page files'));
      };
      worker.addEventListener('statechange', check);
      check();
    });
    return { ok: true, detail: 'Saved. This page now reloads without a connection.' };
  } catch (error) {
    if (error === late) return { ok: false, detail: 'Still saving after a minute. Until that ends, a reload needs a connection.' };
    return { ok: false, detail: `Not saved (${error.message}), so a reload needs a connection. The model itself is cached.` };
  } finally {
    clearTimeout(timer);
  }
}
