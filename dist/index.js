"use strict";
var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// src/index.ts
var index_exports = {};
__export(index_exports, {
  AgentWorkflowEngine: () => AgentWorkflowEngine,
  AgentWorkflowError: () => AgentWorkflowError,
  AudioProcessor: () => AudioProcessor,
  CiRunnerPlanError: () => CiRunnerPlanError,
  DEFAULT_INFERENCE_RUBRIC: () => DEFAULT_INFERENCE_RUBRIC,
  DealGateError: () => DealGateError,
  EdgeInfer: () => EdgeInfer,
  EventEmitter: () => EventEmitter,
  ImageProcessor: () => ImageProcessor,
  IndexedDbVectorStore: () => IndexedDbVectorStore,
  LogisticsComplianceError: () => LogisticsComplianceError,
  LogisticsCompliancePipeline: () => LogisticsCompliancePipeline,
  MatryoshkaIndex: () => MatryoshkaIndex,
  MemoryVectorStore: () => MemoryVectorStore,
  MockLanguageModel: () => MockLanguageModel,
  ModelCache: () => ModelCache,
  OnnxCausalLM: () => OnnxCausalLM,
  PAGED_ATTENTION_BLOCK_SIZE: () => PAGED_ATTENTION_BLOCK_SIZE,
  PAGED_ATTENTION_MAX_HEAD_DIM: () => PAGED_ATTENTION_MAX_HEAD_DIM,
  PAGED_ATTENTION_WGSL: () => PAGED_ATTENTION_WGSL,
  PAGED_ATTENTION_WORKGROUP_SIZE: () => PAGED_ATTENTION_WORKGROUP_SIZE,
  PagedAttentionError: () => PagedAttentionError,
  RuntimeManager: () => RuntimeManager,
  SpeculativeDecoder: () => SpeculativeDecoder,
  StreamingAudioBuffer: () => StreamingAudioBuffer,
  TENSOR_REDUCTION_WGSL: () => TENSOR_REDUCTION_WGSL,
  Tokenizer: () => Tokenizer,
  calculateKernelThroughput: () => calculateKernelThroughput,
  cpuReferenceReduction: () => cpuReferenceReduction,
  createMatryoshkaEmbedder: () => createMatryoshkaEmbedder,
  dequantizeInt8: () => dequantizeInt8,
  embedMatryoshka: () => embedMatryoshka,
  evaluateClientDealDeployment: () => evaluateClientDealDeployment,
  l2Normalize: () => l2Normalize,
  planCiPipeline: () => planCiPipeline,
  probability: () => probability,
  quantizeInt8: () => quantizeInt8,
  repairInferenceOutput: () => repairInferenceOutput,
  residualDistribution: () => residualDistribution,
  runAgentWorkflow: () => runAgentWorkflow,
  runPagedAttention: () => runPagedAttention,
  runVerifyRepairBatch: () => runVerifyRepairBatch,
  sample: () => sample,
  softmax: () => softmax,
  truncateAndNormalize: () => truncateAndNormalize,
  validateTradeDocument: () => validateTradeDocument,
  verifyInferenceOutput: () => verifyInferenceOutput
});
module.exports = __toCommonJS(index_exports);

// src/events.ts
var EventEmitter = class {
  constructor() {
    this.listeners = {};
  }
  on(event, callback) {
    if (!this.listeners[event]) this.listeners[event] = [];
    this.listeners[event].push(callback);
  }
  emit(event, ...args) {
    if (this.listeners[event]) {
      this.listeners[event].forEach((cb) => cb(...args));
    }
  }
};

// src/download.ts
async function readBody(response, url, onProgress) {
  if (!onProgress) return response.arrayBuffer();
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress({ url, loaded: buffer.byteLength, total: buffer.byteLength, fromCache: false, done: true });
    return buffer;
  }
  const declared = Number(response.headers.get("content-length"));
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  const total = () => declared > 0 && loaded <= declared ? declared : void 0;
  onProgress({ url, loaded, total: total(), fromCache: false, done: false });
  for (; ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ url, loaded, total: total(), fromCache: false, done: false });
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress({ url, loaded, total: loaded, fromCache: false, done: true });
  return bytes.buffer;
}
function checkDownloadAbort(signal) {
  if (signal?.aborted) throw signal.reason ?? new DOMException("Download aborted", "AbortError");
}
async function withDownloadDeadline(operation, options = {}) {
  const timeout = options.downloadTimeoutMs ?? 12e4;
  if (!Number.isFinite(timeout) || timeout <= 0 || timeout > 2147483647) {
    throw new RangeError("downloadTimeoutMs must be between 0 and 2147483647 milliseconds");
  }
  const controller = new AbortController();
  const abort = () => controller.abort(options.signal?.reason);
  if (options.signal?.aborted) abort();
  else options.signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => controller.abort(new DOMException("Download deadline exceeded", "TimeoutError")), timeout);
  let onAbort = () => {
  };
  try {
    checkDownloadAbort(controller.signal);
    const cancelled = new Promise((_, reject) => {
      onAbort = () => reject(controller.signal.reason ?? new DOMException("Download aborted", "AbortError"));
      controller.signal.addEventListener("abort", onAbort, { once: true });
    });
    return await Promise.race([operation(controller.signal), cancelled]);
  } finally {
    clearTimeout(timer);
    controller.signal.removeEventListener("abort", onAbort);
    options.signal?.removeEventListener("abort", abort);
  }
}

// src/model-cache.ts
var ModelCache = class extends EventEmitter {
  constructor(cacheName = "edgeinfer-models") {
    super();
    this.cacheName = cacheName;
  }
  /**
   * Fetch a file, or return it from the Cache API. The cache is an optimisation:
   * when the browser refuses it (private windows, full disk, blocked storage)
   * the download still succeeds and a `cacheError` event is emitted.
   */
  async getModel(url, forceDownload = false, options = {}) {
    return withDownloadDeadline(async (signal) => {
      let cache;
      let cached;
      try {
        cache = typeof caches === "undefined" ? void 0 : await caches.open(this.cacheName);
        cached = !forceDownload && cache ? await cache.match(url) : void 0;
      } catch (error) {
        cache = void 0;
        this.emit("cacheError", error);
      }
      checkDownloadAbort(signal);
      if (cached) {
        const buffer2 = await cached.arrayBuffer();
        checkDownloadAbort(signal);
        options.onProgress?.({
          url,
          loaded: buffer2.byteLength,
          total: buffer2.byteLength,
          fromCache: true,
          done: true
        });
        return buffer2;
      }
      this.emit("downloadStart", url);
      checkDownloadAbort(signal);
      const response = await fetch(url, { signal });
      if (!response.ok) {
        await response.body?.cancel();
        throw new Error(`EdgeInfer: failed to fetch model from ${url} - HTTP ${response.status} ${response.statusText}`);
      }
      if (response.status === 206 || response.headers.has("content-range")) {
        await response.body?.cancel();
        throw new Error("EdgeInfer: partial model responses are not supported");
      }
      const buffer = await readBody(response, url, options.onProgress);
      checkDownloadAbort(signal);
      if (cache) {
        try {
          await cache.put(url, new Response(buffer, { headers: response.headers }));
        } catch (error) {
          this.emit("cacheError", error);
        }
      }
      checkDownloadAbort(signal);
      this.emit("downloadComplete", url);
      return buffer;
    }, options);
  }
};

// src/runtime-manager.ts
var ort = __toESM(require("onnxruntime-web"));
var ADAPTER_TIMEOUT_MS = 5e3;
var _RuntimeManager = class _RuntimeManager {
  /**
   * Detect GPU capabilities and recommend the best execution configuration.
   */
  static async detectCapabilities() {
    if (this.cachedCapabilities) return this.cachedCapabilities;
    const capabilities = {
      provider: "wasm",
      hasWebGPU: false,
      hasWebNN: false,
      estimatedVRAM: 0,
      adapterLimits: null,
      vramProbe: null,
      recommendedQuantization: "int8"
    };
    if (typeof navigator !== "undefined" && "gpu" in navigator) {
      try {
        const gpu = navigator.gpu;
        const adapter = await _RuntimeManager.withTimeout(
          Promise.resolve(gpu.requestAdapter()),
          ADAPTER_TIMEOUT_MS
        );
        const software = adapter?.info?.isFallbackAdapter ?? adapter?.isFallbackAdapter;
        if (adapter && software !== true) {
          capabilities.hasWebGPU = true;
          capabilities.provider = "webgpu";
          const maxBufferSize = adapter.limits?.maxBufferSize || 0;
          const maxStorageSize = adapter.limits?.maxStorageBufferBindingSize || 0;
          capabilities.adapterLimits = {
            maxBufferSize,
            maxStorageBufferBindingSize: maxStorageSize
          };
          const probe = await _RuntimeManager.probeVRAM(adapter);
          capabilities.vramProbe = probe;
          capabilities.estimatedVRAM = probe.available ? probe.maxAllocationBytes : Math.max(maxBufferSize, maxStorageSize);
          const vramGB = capabilities.estimatedVRAM / (1024 * 1024 * 1024);
          if (vramGB >= 4) {
            capabilities.recommendedQuantization = "fp16";
          } else if (vramGB >= 1) {
            capabilities.recommendedQuantization = "int8";
          } else {
            capabilities.recommendedQuantization = "int4";
          }
        }
      } catch {
      }
    }
    if (typeof navigator !== "undefined" && "ml" in navigator) {
      try {
        const ml = navigator.ml;
        if (ml) {
          capabilities.hasWebNN = true;
          if (!capabilities.hasWebGPU) {
            capabilities.provider = "webnn";
          }
        }
      } catch {
      }
    }
    this.cachedCapabilities = capabilities;
    return capabilities;
  }
  /**
   * Get the best available execution provider with smart fallback.
   * Priority: WebGPU → WebNN → WASM
   */
  static async getBestExecutionProvider() {
    const caps = await this.detectCapabilities();
    return caps.provider;
  }
  /**
   * Create an ONNX inference session with automatic provider selection.
   * Falls back gracefully if the preferred provider fails.
   *
   * Returns BOTH the session and the provider that actually served it. The
   * detected capability (`detectCapabilities().provider`) is only a preference:
   * a provider can be detected as available and still fail to create a session
   * (for example onnxruntime-web only registers the WebGPU execution provider
   * in some builds/versions). Callers must report the returned `provider`, not
   * the detected one, or `EdgeInfer.executionProvider` will lie.
   */
  static async createSession(modelBuffer, providers) {
    const requestedProviders = providers || [await this.getBestExecutionProvider()];
    const failures = [];
    for (const provider of requestedProviders) {
      try {
        const session2 = await ort.InferenceSession.create(
          modelBuffer,
          {
            executionProviders: [provider],
            graphOptimizationLevel: "all"
          }
        );
        return { session: session2, provider, failures };
      } catch (err) {
        failures.push({ provider, message: err instanceof Error ? err.message : String(err) });
        console.warn(`EdgeInfer: Failed to create session with provider "${provider}", trying next...`, err);
      }
    }
    console.warn("EdgeInfer: All preferred providers failed, falling back to WASM");
    const session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    return { session, provider: "wasm", failures };
  }
  /**
   * Empirically probe the largest single storage buffer the adapter's device
   * will allocate. Allocates and destroys one buffer at a time; never relies on
   * `maxBufferSize` as if it were physical VRAM.
   */
  static async probeVRAM(adapter, options = {}) {
    const limits = {
      maxBufferSize: Number(adapter?.limits?.maxBufferSize) || 0,
      maxStorageBufferBindingSize: Number(adapter?.limits?.maxStorageBufferBindingSize) || 0
    };
    const unavailable = {
      available: false,
      maxAllocationBytes: 0,
      testedAllocations: [],
      failedAllocationBytes: null,
      adapterLimits: limits,
      deviceCreated: false,
      probe: "unavailable"
    };
    if (!adapter || typeof adapter.requestDevice !== "function") return unavailable;
    let device;
    try {
      device = await adapter.requestDevice();
    } catch {
      return unavailable;
    }
    if (!device || typeof device.createBuffer !== "function") {
      return { ...unavailable, deviceCreated: Boolean(device) };
    }
    const MIB = 1024 * 1024;
    const start = Math.max(1, options.startBytes ?? 64 * MIB);
    const configuredMax = Math.max(start, options.maxBytes ?? 4 * 1024 * MIB);
    const max = limits.maxBufferSize > 0 ? Math.min(configuredMax, limits.maxBufferSize) : configuredMax;
    const step = Math.max(1, options.stepBytes ?? 32 * MIB);
    const tested = [];
    const STORAGE = 128;
    const COPY_DST = 8;
    const scoped = typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
    const attempt = async (size2) => {
      tested.push(size2);
      if (scoped) {
        device.pushErrorScope("validation");
        device.pushErrorScope("out-of-memory");
      }
      let created = true;
      try {
        const buffer = device.createBuffer({ size: size2, usage: STORAGE | COPY_DST });
        buffer?.destroy?.();
      } catch {
        created = false;
      }
      if (scoped) {
        try {
          const outOfMemory = await device.popErrorScope();
          const invalid = await device.popErrorScope();
          if (outOfMemory || invalid) created = false;
        } catch {
          created = false;
        }
      }
      return created;
    };
    let low = 0;
    let high = 0;
    let size = Math.min(start, max);
    while (size >= 1) {
      if (await attempt(size)) {
        low = size;
        break;
      }
      high = size;
      if (size === 1) break;
      size = Math.max(1, Math.floor(size / 2));
    }
    if (low === 0) {
      device.destroy?.();
      return {
        ...unavailable,
        testedAllocations: tested,
        failedAllocationBytes: high || null,
        deviceCreated: true,
        probe: "limits"
      };
    }
    let next = Math.min(max, low * 2);
    while (next > low && tested.length < 16) {
      if (await attempt(next)) {
        low = next;
        next = Math.min(max, low * 2);
        if (low === max) break;
      } else {
        high = next;
        break;
      }
    }
    if (high === 0) high = Math.min(max, low * 2);
    while (high - low > step && tested.length < 24) {
      const mid = Math.floor((low + high) / 2);
      if (mid <= low || mid >= high) break;
      if (await attempt(mid)) low = mid;
      else high = mid;
    }
    device.destroy?.();
    return {
      available: true,
      maxAllocationBytes: low,
      testedAllocations: tested,
      failedAllocationBytes: high > low ? high : null,
      adapterLimits: limits,
      deviceCreated: true,
      probe: "empirical"
    };
  }
  /**
   * Resolve `promise`, or resolve to `null` if it has not settled within `ms`.
   * Used to stop a hung GPU driver from blocking model loading forever.
   */
  static withTimeout(promise, ms) {
    let timer;
    return Promise.race([
      promise.then((v) => {
        clearTimeout(timer);
        return v;
      }),
      new Promise((resolve) => {
        timer = setTimeout(() => {
          console.warn(`EdgeInfer: navigator.gpu.requestAdapter() did not settle within ${ms}ms; falling back to WASM.`);
          resolve(null);
        }, ms);
        if (typeof timer?.unref === "function") timer.unref();
      })
    ]);
  }
  /**
   * Estimate if a model of given size (bytes) can fit in available VRAM.
   */
  static async canFitModel(modelSizeBytes) {
    const caps = await this.detectCapabilities();
    if (!caps.hasWebGPU) return true;
    return caps.estimatedVRAM >= modelSizeBytes * 1.5;
  }
  /**
   * Reset cached capabilities (useful for testing or re-detection).
   */
  static resetCache() {
    this.cachedCapabilities = null;
  }
};
_RuntimeManager.cachedCapabilities = null;
var RuntimeManager = _RuntimeManager;

// src/tokenizer.ts
var WORDPIECE_MAX_WORD_CHARS = 100;
function isCjkIdeograph(codePoint) {
  return codePoint >= 19968 && codePoint <= 40959 || codePoint >= 13312 && codePoint <= 19903 || codePoint >= 131072 && codePoint <= 173791 || codePoint >= 173824 && codePoint <= 177983 || codePoint >= 177984 && codePoint <= 178207 || codePoint >= 178208 && codePoint <= 183983 || codePoint >= 63744 && codePoint <= 64255 || codePoint >= 194560 && codePoint <= 195103;
}
function isBertPunctuation(char) {
  return /[!-/:-@[-`{-~]/.test(char) || /\p{P}/u.test(char);
}
var Tokenizer = class _Tokenizer {
  constructor(config) {
    this.vocab = new Map(Object.entries(config.vocab));
    this.inverseVocab = /* @__PURE__ */ new Map();
    for (const [token, id] of this.vocab) {
      this.inverseVocab.set(id, token);
    }
    this.merges = (config.merges || []).map((m) => {
      if (Array.isArray(m)) {
        return [m[0], m[1]];
      }
      const parts = String(m).split(" ");
      return [parts[0], parts[1]];
    });
    this.specialTokens = new Map(Object.entries(config.specialTokens || {}));
    this.maxLength = config.maxLength || 512;
    this.padTokenId = config.padTokenId ?? 0;
    this.unkTokenId = config.unkTokenId ?? 100;
    this.clsTokenId = config.clsTokenId ?? 101;
    this.sepTokenId = config.sepTokenId ?? 102;
    this.bpeCache = /* @__PURE__ */ new Map();
    this.usesBPE = this.merges.length > 0;
    this.bpeSpaceMarker = config.bpeSpaceMarker ?? "";
    this.cleanText = config.cleanText ?? false;
    this.handleChineseChars = config.handleChineseChars ?? false;
    this.stripAccents = config.stripAccents ?? false;
    this.mergeRanks = /* @__PURE__ */ new Map();
    this.merges.forEach(([first, second], rank) => {
      this.mergeRanks.set(`${first} ${second}`, rank);
    });
    this.lowercase = config.lowercase ?? !this.usesBPE;
  }
  /**
   * Load tokenizer configuration from a JSON URL (tokenizer.json or vocab.json).
   */
  static async fromUrl(url, options = {}) {
    const config = await withDownloadDeadline(async (signal) => {
      const response = await fetch(url, { signal });
      if (!response.ok) {
        await response.body?.cancel();
        throw new Error(`Failed to load tokenizer from ${url}: ${response.status}`);
      }
      return response.json();
    }, options);
    return _Tokenizer.fromJSON(config);
  }
  /**
   * Build a tokenizer from already-parsed JSON: a HuggingFace `tokenizer.json`
   * or a plain `{ token: id }` vocabulary.
   */
  static fromJSON(config) {
    if (!config || typeof config !== "object") {
      throw new Error("Tokenizer JSON must be an object");
    }
    if (config.model && config.model.vocab) {
      const specialTokens = {};
      if (config.added_tokens) {
        for (const t of config.added_tokens) {
          specialTokens[t.content] = t.id;
        }
      }
      return new _Tokenizer({
        vocab: config.model.vocab,
        ..._Tokenizer.normalizerConfig(config.normalizer),
        merges: config.model.merges || [],
        specialTokens,
        maxLength: config.truncation?.max_length || 512,
        padTokenId: specialTokens["[PAD]"] ?? 0,
        unkTokenId: specialTokens["[UNK]"] ?? 100,
        clsTokenId: specialTokens["[CLS]"] ?? 101,
        sepTokenId: specialTokens["[SEP]"] ?? 102
      });
    }
    return new _Tokenizer({ vocab: config });
  }
  static normalizerConfig(normalizer) {
    if (normalizer === void 0) return {};
    if (normalizer === null) return { lowercase: false };
    if (typeof normalizer !== "object") throw new Error("Unsupported tokenizer normalizer");
    const value = normalizer;
    if (value.type === "Lowercase") return { lowercase: true };
    if (value.type === "BertNormalizer" && typeof value.lowercase === "boolean" && typeof value.clean_text === "boolean" && typeof value.handle_chinese_chars === "boolean" && (value.strip_accents === null || value.strip_accents === void 0 || typeof value.strip_accents === "boolean")) {
      return {
        lowercase: value.lowercase,
        cleanText: value.clean_text,
        handleChineseChars: value.handle_chinese_chars,
        // HuggingFace: an unset strip_accents follows lowercase. Every uncased
        // BERT and MiniLM export ships `"strip_accents": null, "lowercase": true`.
        stripAccents: value.strip_accents ?? value.lowercase
      };
    }
    throw new Error("Unsupported tokenizer normalizer; only identity, Lowercase, or a complete BertNormalizer is supported");
  }
  /**
   * Encode text into token IDs with attention mask.
   * Handles WordPiece tokenization for BERT-like models.
   */
  encode(text, options) {
    const addSpecial = options?.addSpecialTokens !== false;
    const maxLen = options?.maxLength || this.maxLength;
    const padding = options?.padding ?? false;
    const words = this.preTokenize(text);
    const tokenIds = [];
    if (addSpecial) {
      tokenIds.push(this.clsTokenId);
    }
    for (const word of words) {
      const subTokens = this.tokenizeWord(word);
      for (const subToken of subTokens) {
        if (tokenIds.length >= maxLen - (addSpecial ? 1 : 0)) break;
        tokenIds.push(subToken);
      }
    }
    if (addSpecial) {
      tokenIds.push(this.sepTokenId);
    }
    const truncated = tokenIds.slice(0, maxLen);
    if (truncated.length === 0) {
      const fallback = new Int32Array([this.padTokenId]);
      return {
        inputIds: fallback,
        attentionMask: new Int32Array([0]),
        inputIdsInt64: _Tokenizer.toInt64(fallback),
        attentionMaskInt64: new BigInt64Array([0n])
      };
    }
    const attentionMask = new Int32Array(padding ? maxLen : truncated.length);
    attentionMask.fill(1, 0, truncated.length);
    const inputIds = new Int32Array(padding ? maxLen : truncated.length);
    inputIds.set(truncated);
    if (padding) {
      inputIds.fill(this.padTokenId, truncated.length);
    }
    return {
      inputIds,
      attentionMask,
      inputIdsInt64: _Tokenizer.toInt64(inputIds),
      attentionMaskInt64: _Tokenizer.toInt64(attentionMask)
    };
  }
  /**
   * Decode token IDs back to text.
   */
  decode(tokens) {
    const tokenArray = tokens instanceof Int32Array ? Array.from(tokens) : tokens;
    const words = [];
    for (const id of tokenArray) {
      if (id === this.padTokenId || id === this.clsTokenId || id === this.sepTokenId) continue;
      const token = this.inverseVocab.get(id);
      if (!token) {
        words.push("[UNK]");
      } else if (token.startsWith("##")) {
        if (words.length > 0) {
          words[words.length - 1] += token.slice(2);
        } else {
          words.push(token.slice(2));
        }
      } else if (token.startsWith("\u2581") || token.startsWith("\u0120")) {
        words.push(token.slice(1));
      } else {
        words.push(token);
      }
    }
    return words.join(" ");
  }
  /**
   * Get vocabulary size.
   */
  get vocabSize() {
    return this.vocab.size;
  }
  /**
   * Resolve a special token (e.g. `</s>`, `<|endoftext|>`) to its ID, whether it
   * was declared in `specialTokens` or is present in the main vocabulary.
   */
  getSpecialTokenId(token) {
    return this.specialTokens.get(token) ?? this.vocab.get(token);
  }
  /** Text clean-up in the order HuggingFace's BertNormalizer applies it. */
  normalize(text) {
    let out = text;
    if (this.cleanText) {
      out = out.replace(/[\t\n\r]/g, " ").replace(/[\p{Cc}\p{Cf}\p{Co}\uFFFD]/gu, "").replace(/\s/g, " ");
    }
    if (this.handleChineseChars) {
      let spaced = "";
      for (const char of out) {
        spaced += isCjkIdeograph(char.codePointAt(0)) ? ` ${char} ` : char;
      }
      out = spaced;
    }
    if (this.stripAccents) out = out.normalize("NFD").replace(/\p{Mn}/gu, "");
    if (this.lowercase) out = out.toLowerCase();
    return out;
  }
  /**
   * Pre-tokenize text: normalize, split on whitespace and punctuation boundaries.
   */
  preTokenize(text) {
    const normalized = this.normalize(text).trim();
    if (!normalized) return [];
    const tokens = [];
    let current = "";
    for (const char of normalized) {
      if (/\s/.test(char)) {
        if (current) tokens.push(current);
        current = "";
      } else if (isBertPunctuation(char) && !(this.usesBPE && (char === "+" || char === "="))) {
        if (current) tokens.push(current);
        tokens.push(char);
        current = "";
      } else {
        current += char;
      }
    }
    if (current) tokens.push(current);
    return tokens;
  }
  /**
   * Tokenize a single word using the tokenizer's model type: BPE when a merge
   * table is present, WordPiece otherwise.
   */
  tokenizeWord(word) {
    if (this.usesBPE) return this.tokenizeWordBPE(word);
    if (this.vocab.has(word)) {
      return [this.vocab.get(word)];
    }
    if (Array.from(word).length > WORDPIECE_MAX_WORD_CHARS) return [this.unkTokenId];
    const tokens = [];
    let start = 0;
    while (start < word.length) {
      let end = word.length;
      let found = false;
      while (start < end) {
        let substr = word.slice(start, end);
        if (start > 0) {
          substr = "##" + substr;
        }
        if (this.vocab.has(substr)) {
          tokens.push(this.vocab.get(substr));
          found = true;
          break;
        }
        end--;
      }
      if (!found) return [this.unkTokenId];
      start = end;
    }
    return tokens;
  }
  /**
   * Apply the merge table to a word, then map the resulting pieces to IDs.
   * Unknown pieces fall back to the unknown token rather than throwing, which
   * matches ONNX Runtime's text-tokenizer behaviour.
   */
  tokenizeWordBPE(word) {
    const whole = this.vocab.get(
      this.bpeSpaceMarker ? this.bpeSpaceMarker + word : word
    );
    if (whole !== void 0) return [whole];
    const pieces = this.applyBPE(word);
    const ids = [];
    for (let i = 0; i < pieces.length; i++) {
      const piece = i === 0 && this.bpeSpaceMarker ? this.bpeSpaceMarker + pieces[i] : pieces[i];
      const id = this.vocab.get(piece);
      if (id !== void 0) {
        ids.push(id);
        continue;
      }
      ids.push(this.unkTokenId);
    }
    return ids;
  }
  /**
   * Apply BPE merges to a word (for BPE-style tokenizers like GPT-2/Llama).
   * Merge rules are applied in ascending rank order until no adjacent pair is
   * present in the merge table; caching is keyed on the original word.
   */
  applyBPE(word) {
    const cached = this.bpeCache.get(word);
    if (cached) return cached;
    let tokens = word.split("");
    if (tokens.length <= 1 || this.mergeRanks.size === 0) {
      this.bpeCache.set(word, tokens);
      return tokens;
    }
    while (tokens.length > 1) {
      let bestRank = Number.POSITIVE_INFINITY;
      for (let i = 0; i < tokens.length - 1; i++) {
        const rank = this.mergeRanks.get(`${tokens[i]} ${tokens[i + 1]}`);
        if (rank !== void 0 && rank < bestRank) bestRank = rank;
      }
      if (bestRank === Number.POSITIVE_INFINITY) break;
      const merged = [];
      for (let i = 0; i < tokens.length; i++) {
        if (i < tokens.length - 1 && this.mergeRanks.get(`${tokens[i]} ${tokens[i + 1]}`) === bestRank) {
          merged.push(tokens[i] + tokens[i + 1]);
          i++;
        } else {
          merged.push(tokens[i]);
        }
      }
      if (merged.length === tokens.length) break;
      tokens = merged;
    }
    this.bpeCache.set(word, tokens);
    return tokens;
  }
  static toInt64(values) {
    const out = new BigInt64Array(values.length);
    for (let i = 0; i < values.length; i++) out[i] = BigInt(values[i]);
    return out;
  }
};

// src/image-processor.ts
var ImageProcessor = class {
  static imageDataToFloat32Array(imageData, options = {}) {
    const { normalize = true, layout = "NCHW" } = options;
    const { width, height, data } = imageData;
    const size = width * height;
    const float32Data = new Float32Array(size * 3);
    for (let i = 0; i < size; i++) {
      const r = data[i * 4];
      const g = data[i * 4 + 1];
      const b = data[i * 4 + 2];
      const nr = normalize ? r / 255 : r;
      const ng = normalize ? g / 255 : g;
      const nb = normalize ? b / 255 : b;
      if (layout === "NCHW") {
        float32Data[i] = nr;
        float32Data[size + i] = ng;
        float32Data[2 * size + i] = nb;
      } else {
        float32Data[i * 3] = nr;
        float32Data[i * 3 + 1] = ng;
        float32Data[i * 3 + 2] = nb;
      }
    }
    return float32Data;
  }
};

// src/audio-processor.ts
var StreamingAudioBuffer = class {
  constructor(frameSize = 400, hopSize = 160) {
    if (frameSize <= 0 || hopSize <= 0) {
      throw new Error(`Invalid frameSize (${frameSize}) or hopSize (${hopSize})`);
    }
    this.frameSize = frameSize;
    this.hopSize = hopSize;
    this.buffer = new Float32Array(0);
  }
  get length() {
    return this.buffer.length;
  }
  reset() {
    this.buffer = new Float32Array(0);
  }
  push(chunk) {
    if (chunk.length === 0) return [];
    const merged = new Float32Array(this.buffer.length + chunk.length);
    merged.set(this.buffer, 0);
    merged.set(chunk, this.buffer.length);
    const frames = [];
    let offset = 0;
    while (offset + this.frameSize <= merged.length) {
      frames.push(merged.slice(offset, offset + this.frameSize));
      offset += this.hopSize;
    }
    if (offset < merged.length) {
      this.buffer = merged.slice(offset);
    } else {
      this.buffer = new Float32Array(0);
    }
    return frames;
  }
  flush() {
    if (this.buffer.length === 0) return null;
    const remaining = this.buffer;
    this.reset();
    return remaining;
  }
};
var AudioProcessor = class _AudioProcessor {
  static hzToMel(hz) {
    return 2595 * Math.log10(1 + hz / 700);
  }
  static melToHz(mel) {
    return 700 * (Math.pow(10, mel / 2595) - 1);
  }
  static applyPreEmphasis(samples, alpha = 0.97) {
    if (alpha === 0 || samples.length <= 1) {
      return new Float32Array(samples);
    }
    const out = new Float32Array(samples.length);
    out[0] = samples[0];
    for (let i = 1; i < samples.length; i++) {
      out[i] = samples[i] - alpha * samples[i - 1];
    }
    return out;
  }
  static getWindow(size, type = "hann") {
    const win = new Float32Array(size);
    if (type === "rectangular" || size <= 1) {
      win.fill(1);
      return win;
    }
    const denom = size - 1;
    for (let i = 0; i < size; i++) {
      if (type === "hann") {
        win[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / denom));
      } else {
        win[i] = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / denom);
      }
    }
    return win;
  }
  static frameAudio(samples, options = {}) {
    const {
      frameSize = 400,
      hopSize = 160,
      window = "hann",
      preEmphasis = 0.97
    } = options;
    if (frameSize <= 0 || hopSize <= 0) {
      throw new Error(`Invalid frameSize (${frameSize}) or hopSize (${hopSize})`);
    }
    const filtered = _AudioProcessor.applyPreEmphasis(samples, preEmphasis);
    const win = _AudioProcessor.getWindow(frameSize, window);
    const frames = [];
    for (let start = 0; start + frameSize <= filtered.length; start += hopSize) {
      const frame = new Float32Array(frameSize);
      for (let i = 0; i < frameSize; i++) {
        frame[i] = filtered[start + i] * win[i];
      }
      frames.push(frame);
    }
    return frames;
  }
  static computePowerSpectrum(frame, fftSize = 512) {
    const numBins = Math.floor(fftSize / 2) + 1;
    const power = new Float32Array(numBins);
    const frameLen = Math.min(frame.length, fftSize);
    for (let k = 0; k < numBins; k++) {
      let real = 0;
      let imag = 0;
      const angleStep = 2 * Math.PI * k / fftSize;
      for (let n = 0; n < frameLen; n++) {
        const angle = angleStep * n;
        real += frame[n] * Math.cos(angle);
        imag -= frame[n] * Math.sin(angle);
      }
      power[k] = real * real + imag * imag;
    }
    return power;
  }
  static createMelFilterbank(numMelBins = 80, sampleRate = 16e3, fftSize = 512, minFreq = 0, maxFreq) {
    const topFreq = maxFreq ?? sampleRate / 2;
    const numFreqBins = Math.floor(fftSize / 2) + 1;
    const minMel = _AudioProcessor.hzToMel(minFreq);
    const maxMel = _AudioProcessor.hzToMel(topFreq);
    const melPoints = new Float32Array(numMelBins + 2);
    const hzPoints = new Float32Array(numMelBins + 2);
    const binPoints = new Int32Array(numMelBins + 2);
    for (let i = 0; i < numMelBins + 2; i++) {
      melPoints[i] = minMel + i * (maxMel - minMel) / (numMelBins + 1);
      hzPoints[i] = _AudioProcessor.melToHz(melPoints[i]);
      binPoints[i] = Math.min(
        numFreqBins - 1,
        Math.floor((fftSize + 1) * hzPoints[i] / sampleRate)
      );
    }
    const filterbank = [];
    for (let m = 1; m <= numMelBins; m++) {
      const filter = new Float32Array(numFreqBins);
      const left = binPoints[m - 1];
      const center = binPoints[m];
      const right = binPoints[m + 1];
      for (let k = left; k < center; k++) {
        if (center > left) {
          filter[k] = (k - left) / (center - left);
        }
      }
      for (let k = center; k <= right; k++) {
        if (right > center) {
          filter[k] = (right - k) / (right - center);
        }
      }
      filterbank.push(filter);
    }
    return filterbank;
  }
  static extractMelSpectrogram(samples, options = {}) {
    const {
      sampleRate = 16e3,
      fftSize = 512,
      numMelBins = 80,
      minFreq = 0,
      maxFreq = 8e3,
      logMel = true,
      epsilon = 1e-6,
      layout = "NTC"
    } = options;
    const frames = _AudioProcessor.frameAudio(samples, options);
    const numFrames = frames.length;
    if (numFrames === 0) {
      return {
        data: new Float32Array(0),
        shape: layout === "NTC" ? [1, 0, numMelBins] : [1, numMelBins, 0],
        numFrames: 0,
        numBins: numMelBins
      };
    }
    const filterbank = _AudioProcessor.createMelFilterbank(
      numMelBins,
      sampleRate,
      fftSize,
      minFreq,
      maxFreq
    );
    const totalElements = numFrames * numMelBins;
    const data = new Float32Array(totalElements);
    for (let f = 0; f < numFrames; f++) {
      const power = _AudioProcessor.computePowerSpectrum(frames[f], fftSize);
      for (let m = 0; m < numMelBins; m++) {
        const filter = filterbank[m];
        let energy = 0;
        for (let k = 0; k < filter.length; k++) {
          energy += power[k] * filter[k];
        }
        const val = logMel ? Math.log(Math.max(energy, epsilon)) : energy;
        if (layout === "NTC") {
          data[f * numMelBins + m] = val;
        } else {
          data[m * numFrames + f] = val;
        }
      }
    }
    const shape = layout === "NTC" ? [1, numFrames, numMelBins] : [1, numMelBins, numFrames];
    return {
      data,
      shape,
      numFrames,
      numBins: numMelBins
    };
  }
};

// src/edgeinfer.ts
var ort2 = __toESM(require("onnxruntime-web"));

// src/run-queue.ts
var lastRun = Promise.resolve();
function runExclusive(run) {
  const result = lastRun.then(run, run);
  lastRun = result.catch(() => void 0);
  return result;
}

// src/edgeinfer.ts
function throwIfAborted(signal) {
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException("Generation aborted", "AbortError");
  }
}
function normalizeChatMessages(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new Error("chat requires at least one message");
  }
  return messages.map((message, index) => {
    if (!message || typeof message !== "object") {
      throw new Error(`chat message ${index} must be an object`);
    }
    if (message.role !== "system" && message.role !== "user" && message.role !== "assistant") {
      throw new Error(`chat message ${index} has an invalid role`);
    }
    if (typeof message.content !== "string") {
      throw new Error(`chat message ${index} content must be a string`);
    }
    return { role: message.role, content: message.content };
  });
}
function defaultChatTemplate(messages) {
  return `${messages.map((message) => `<|${message.role}|>${message.content}`).join("\n")}
<|assistant|>`;
}
var EdgeInfer = class _EdgeInfer {
  constructor(session, modelSize, provider, int64Inputs, tokenizer, providerFailures = []) {
    this.tokenizer = null;
    this._provider = "wasm";
    this.session = session;
    this._inputNames = session.inputNames;
    this._outputNames = session.outputNames;
    this._modelSize = modelSize;
    this._provider = provider;
    this._int64Inputs = int64Inputs;
    this.tokenizer = tokenizer || null;
    this._providerFailures = providerFailures;
  }
  /**
   * Load a model from URL with automatic caching and optimal provider selection.
   */
  static async load(modelUrl, options) {
    const cache = new ModelCache(options?.cacheName);
    const buffer = await cache.getModel(modelUrl, options?.forceDownload, options);
    return _EdgeInfer.fromBuffer(buffer, options);
  }
  /**
   * Create an EdgeInfer instance from a pre-loaded model buffer.
   */
  static async fromBuffer(buffer, options) {
    checkDownloadAbort(options?.signal);
    const { session, provider, failures } = await RuntimeManager.createSession(
      buffer,
      options?.executionProviders
    );
    try {
      checkDownloadAbort(options?.signal);
      let tokenizer;
      if (options?.tokenizerUrl) {
        const json = await new ModelCache(options.cacheName).getModel(options.tokenizerUrl, options.forceDownload, options);
        tokenizer = Tokenizer.fromJSON(JSON.parse(new TextDecoder().decode(json)));
      } else if (options?.tokenizerConfig) {
        tokenizer = new Tokenizer(options.tokenizerConfig);
      }
      checkDownloadAbort(options?.signal);
      return new _EdgeInfer(session, buffer.byteLength, provider, options?.int64Inputs ?? false, tokenizer, failures);
    } catch (error) {
      try {
        await session.release();
      } catch {
      }
      throw error;
    }
  }
  /**
   * Set or replace the tokenizer after model load.
   */
  setTokenizer(tokenizer) {
    this.tokenizer = tokenizer;
  }
  /**
   * Low-level tensor inference.
   * Pass raw tensor inputs and get raw tensor outputs.
   *
   * `shapes` optionally gives the ONNX tensor shape per input name. When an
   * input has no explicit shape it defaults to `[1, data.length]`, which is
   * correct for 2-D sequence inputs (`input_ids`, `attention_mask`) but wrong
   * for anything of higher rank — a vision model declaring
   * `pixel_values: [1,3,224,224]` is rank 4 and rejects a rank-2 tensor with
   * "Invalid rank for input". Pass `shapes` for such models.
   */
  async predict(inputs, shapes) {
    const results = await this.runInference(inputs, shapes);
    const outputMap = {};
    for (const [key, tensor] of Object.entries(results)) {
      outputMap[key] = tensor.data;
    }
    return outputMap;
  }
  /**
   * Classify text using the loaded model.
   * Requires a tokenizer to be configured.
   */
  async classify(text) {
    this.requireTokenizer();
    const encoding = this.tokenizer.encode(text, { addSpecialTokens: true });
    const inputs = this.textInputs(encoding);
    const result = await this.predict(inputs);
    const output = result[this._outputNames[0]];
    if (!output) return [];
    const probs = this.softmax(output);
    return Array.from(probs).map((score, idx) => ({
      label: `Class_${idx}`,
      score
    })).sort((a, b) => b.score - a.score);
  }
  /**
   * Generate text embeddings for semantic search / RAG.
   * Returns a Float32Array of embedding dimensions.
   */
  async embed(text) {
    this.requireTokenizer();
    const encoding = this.tokenizer.encode(text, { addSpecialTokens: true });
    const inputs = this.textInputs(encoding);
    const result = await this.runInference(inputs);
    const output = result[this._outputNames[0]];
    if (!output) return new Float32Array();
    if (output.type !== "float32") {
      throw new Error("EdgeInfer: Embedding output must be a float32 tensor.");
    }
    return this.poolEmbedding(output.data, output.dims, encoding.attentionMask);
  }
  /**
   * Generate Matryoshka-truncated embeddings at specified dimension.
   * Supports variable-dimension MRL embeddings (64d → 256d → 768d).
   */
  async embedMatryoshka(text, dimension) {
    const fullEmbedding = await this.embed(text);
    if (dimension >= fullEmbedding.length) return fullEmbedding;
    const truncated = fullEmbedding.slice(0, dimension);
    return this.l2Normalize(truncated);
  }
  /**
   * Greedy or temperature-sampled autoregressive generation.
   *
   * Decoder models that expose `present.*` outputs and `past_key_values.*`
   * inputs reuse those tensors across steps (KV-cache). Models without cache
   * inputs are re-run over the full sequence each step.
   */
  async generate(prompt, options = {}) {
    this.requireTokenizer();
    const tokenIds = [];
    for await (const event of this.generateStream(prompt, options)) {
      tokenIds.push(event.tokenId);
    }
    return {
      text: this.tokenizer.decode(tokenIds),
      tokenIds
    };
  }
  /**
   * Stream generated tokens. The decoder loop is identical to generate(), but
   * each token is yielded as soon as it is chosen so a UI can paint before the
   * full completion finishes.
   */
  async *generateStream(prompt, options = {}) {
    this.requireTokenizer();
    const maxNewTokens = Math.max(0, options.maxNewTokens ?? 64);
    const temperature = options.temperature ?? 0;
    const topK = options.topK ?? 0;
    const tokenizer = this.tokenizer;
    const eosTokenId = options.eosTokenId ?? tokenizer.getSpecialTokenId("</s>") ?? tokenizer.getSpecialTokenId("<|endoftext|>");
    const encoding = tokenizer.encode(prompt, { addSpecialTokens: true });
    const promptIds = Array.from(encoding.inputIds);
    const int64 = this.isInt64Input("input_ids");
    const makeIds = (values) => int64 ? BigInt64Array.from(values, (v) => BigInt(v)) : Int32Array.from(values);
    const dtype = int64 ? "int64" : "int32";
    let current = promptIds;
    let past = {};
    const generated = [];
    for (let step = 0; step < maxNewTokens; step++) {
      throwIfAborted(options.signal);
      const totalLength = promptIds.length + generated.length;
      const inputs = {
        input_ids: new ort2.Tensor(dtype, makeIds(current), [1, current.length]),
        attention_mask: new ort2.Tensor(dtype, makeIds(new Array(totalLength).fill(1)), [1, totalLength])
      };
      if (this._inputNames.includes("position_ids")) {
        const offset = totalLength - current.length;
        inputs.position_ids = new ort2.Tensor(
          dtype,
          makeIds(current.map((_, i) => offset + i)),
          [1, current.length]
        );
      }
      for (const [name, tensor] of Object.entries(past)) {
        if (this._inputNames.includes(name)) inputs[name] = tensor;
      }
      const results = await runExclusive(() => this.session.run(inputs));
      const logits = this.findLogits(results);
      const next = this.pickNextToken(logits, temperature, topK);
      generated.push(next);
      yield {
        tokenId: next,
        text: tokenizer.decode([next]),
        index: generated.length - 1
      };
      if (eosTokenId !== void 0 && next === eosTokenId) break;
      const nextPast = {};
      for (const outputName of this._outputNames) {
        const inputName = _EdgeInfer.pastInputName(outputName);
        if (inputName && this._inputNames.includes(inputName) && results[outputName]) {
          nextPast[inputName] = results[outputName];
        }
      }
      if (Object.keys(nextPast).length > 0) {
        past = nextPast;
        current = [next];
      } else {
        past = {};
        current = [...promptIds, ...generated];
      }
    }
  }
  /**
   * Stream a chat completion using a role-marker template. The default template
   * is model-agnostic; pass `chatTemplate` to match the target tokenizer.
   */
  async *chatStream(messages, options = {}) {
    this.requireTokenizer();
    const normalized = normalizeChatMessages(messages);
    const prompt = (options.chatTemplate ?? defaultChatTemplate)(normalized);
    yield* this.generateStream(prompt, options);
  }
  /** Collect a chat completion. */
  async chat(messages, options = {}) {
    this.requireTokenizer();
    const normalized = normalizeChatMessages(messages);
    const prompt = (options.chatTemplate ?? defaultChatTemplate)(normalized);
    const tokenIds = [];
    for await (const event of this.generateStream(prompt, options)) {
      tokenIds.push(event.tokenId);
    }
    return {
      text: this.tokenizer.decode(tokenIds),
      tokenIds,
      prompt
    };
  }
  /** Pick the last-token logits from the first output that looks like logits. */
  findLogits(results) {
    const exact = results["logits"];
    if (exact) return exact;
    for (const name of Object.keys(results)) {
      if (name.toLowerCase().includes("logits")) return results[name];
    }
    return results[this._outputNames[0]];
  }
  /** Argmax (temperature 0) or temperature/top-k sampling over last-token logits. */
  pickNextToken(logits, temperature, topK) {
    const dims = logits.dims;
    const vocabSize = dims[dims.length - 1];
    const seqLen = dims.length >= 3 ? dims[dims.length - 2] : 1;
    const data = logits.data;
    const offset = Math.max(0, (seqLen - 1) * vocabSize);
    if (temperature <= 0) {
      let best = 0;
      let bestValue = -Infinity;
      for (let i = 0; i < vocabSize; i++) {
        const value = data[offset + i];
        if (value > bestValue) {
          bestValue = value;
          best = i;
        }
      }
      return best;
    }
    const scaled = new Float32Array(vocabSize);
    let maxLogit = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      scaled[i] = data[offset + i] / temperature;
      if (scaled[i] > maxLogit) maxLogit = scaled[i];
    }
    const candidates = [];
    let sum = 0;
    for (let i = 0; i < vocabSize; i++) {
      const prob = Math.exp(scaled[i] - maxLogit);
      candidates.push({ id: i, prob });
      sum += prob;
    }
    if (topK > 0 && topK < candidates.length) {
      candidates.sort((a, b) => b.prob - a.prob);
      candidates.length = topK;
      sum = candidates.reduce((acc, c) => acc + c.prob, 0);
    }
    let sample2 = Math.random() * sum;
    for (const candidate of candidates) {
      sample2 -= candidate.prob;
      if (sample2 <= 0) return candidate.id;
    }
    return candidates[candidates.length - 1].id;
  }
  static pastInputName(outputName) {
    if (!outputName.startsWith("present")) return null;
    return outputName.replace(/^present/, "past_key_values");
  }
  /** Whether the model declares the named input as `tensor(int64)`. */
  isInt64Input(name) {
    if (this._int64Inputs) return true;
    const metadata = this.session.inputMetadata;
    if (!metadata) return false;
    const entry = Array.isArray(metadata) ? metadata.find((input) => input.name === name) : metadata[name];
    return entry?.type === "int64";
  }
  /** Build the text input tensors in the dtype the model declares for each. */
  textInputs(encoding) {
    const inputs = {
      input_ids: this.isInt64Input("input_ids") ? encoding.inputIdsInt64 : encoding.inputIds,
      attention_mask: this.isInt64Input("attention_mask") ? encoding.attentionMaskInt64 : encoding.attentionMask
    };
    if (this._inputNames.includes("token_type_ids")) {
      inputs["token_type_ids"] = this.isInt64Input("token_type_ids") ? new BigInt64Array(encoding.inputIds.length) : new Int32Array(encoding.inputIds.length);
    }
    return inputs;
  }
  /**
   * Sentiment analysis.
   */
  async sentiment(text) {
    const results = await this.classify(text);
    if (results.length === 0) return { label: "unknown", score: 0 };
    const best = results[0];
    const labelMap = {
      "Class_0": "negative",
      "Class_1": "positive",
      "Class_2": "neutral"
    };
    return {
      label: labelMap[best.label] || best.label,
      score: best.score
    };
  }
  /**
   * Classify an image using a vision model.
   */
  async classifyImage(imageData, layout) {
    const effectiveLayout = layout ?? "NCHW";
    const tensorData = ImageProcessor.imageDataToFloat32Array(imageData, { layout: effectiveLayout });
    const inputName = this._inputNames.find(
      (n) => n === "input" || n === "pixel_values" || n === "image"
    ) || this._inputNames[0];
    const result = await this.predict(
      { [inputName]: tensorData },
      { [inputName]: _EdgeInfer.imageShape(imageData, effectiveLayout) }
    );
    const output = result[this._outputNames[0]];
    if (!output) return [];
    const probs = this.softmax(output);
    return Array.from(probs).map((score, idx) => ({
      label: `Class_${idx}`,
      score
    })).sort((a, b) => b.score - a.score).slice(0, 10);
  }
  /**
   * Detect objects in an image.
   */
  async detectObjects(imageData) {
    const tensorData = ImageProcessor.imageDataToFloat32Array(imageData);
    const inputName = this._inputNames.find(
      (n) => n === "input" || n === "pixel_values" || n === "image"
    ) || this._inputNames[0];
    const result = await this.predict(
      { [inputName]: tensorData },
      { [inputName]: _EdgeInfer.imageShape(imageData, "NCHW") }
    );
    const output = result[this._outputNames[0]];
    const detections = [];
    if (output) {
      for (let i = 0; i < output.length; i += 6) {
        const confidence = output[i + 4];
        if (confidence > 0.5) {
          detections.push({
            bbox: [output[i], output[i + 1], output[i + 2], output[i + 3]],
            score: confidence,
            label: `Object_${Math.round(output[i + 5])}`
          });
        }
      }
    }
    return detections.sort((a, b) => b.score - a.score);
  }
  /**
   * Check GPU capabilities and recommended configuration.
   */
  static async getCapabilities() {
    return RuntimeManager.detectCapabilities();
  }
  /**
   * Check if WebGPU is available for accelerated inference.
   */
  static async isWebGPUAvailable() {
    const caps = await RuntimeManager.detectCapabilities();
    return caps.hasWebGPU;
  }
  get inputNames() {
    return this._inputNames;
  }
  get outputNames() {
    return this._outputNames;
  }
  get modelSize() {
    return this._modelSize;
  }
  /** The provider that created the running session, not the one that was hoped for. */
  get executionProvider() {
    return this._provider;
  }
  /** Providers that were tried first and failed, with ONNX Runtime's reason. */
  get providerFailures() {
    return this._providerFailures;
  }
  /**
   * Release all resources (ONNX session, GPU memory).
   */
  dispose() {
    if (this.session) {
      this.session.release();
    }
    this.tokenizer = null;
    RuntimeManager.resetCache();
  }
  // --- Private Helpers ---
  /** Run without discarding the output tensor dimensions needed by embed(). */
  async runInference(inputs, shapes) {
    const tensorInputs = {};
    for (const [key, data] of Object.entries(inputs)) {
      let type;
      if (data instanceof Float32Array) {
        type = "float32";
      } else if (data instanceof BigInt64Array) {
        type = "int64";
      } else {
        type = "int32";
      }
      const shape = shapes?.[key] ?? [1, data.length];
      tensorInputs[key] = new ort2.Tensor(type, data, shape);
    }
    return runExclusive(() => this.session.run(tensorInputs));
  }
  /** ONNX tensor shape for a 3-channel image tensor in the given layout. */
  static imageShape(imageData, layout) {
    const { width, height } = imageData;
    return layout === "NCHW" ? [1, 3, height, width] : [1, height, width, 3];
  }
  requireTokenizer() {
    if (!this.tokenizer) {
      throw new Error(
        "EdgeInfer: No tokenizer configured. Either pass tokenizerUrl/tokenizerConfig in options, or call setTokenizer() before using text-based inference methods."
      );
    }
  }
  softmax(logits) {
    let maxLogit = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sumExp = 0;
    for (let i = 0; i < logits.length; i++) {
      exps[i] = Math.exp(logits[i] - maxLogit);
      sumExp += exps[i];
    }
    for (let i = 0; i < exps.length; i++) {
      exps[i] /= sumExp;
    }
    return exps;
  }
  poolEmbedding(embeddings, dims, attentionMask) {
    if ((dims.length === 1 || dims.length === 2 && dims[0] === 1) && dims[dims.length - 1] > 0) {
      return this.l2Normalize(embeddings);
    }
    if (dims.length !== 3 || dims[0] !== 1 || dims[1] < 1 || dims[2] < 1) {
      throw new Error(
        `EdgeInfer: Unsupported embedding output shape [${dims.join(", ")}]. Expected [hidden], [1, hidden], or [1, sequence, hidden].`
      );
    }
    const [, seqLen, hiddenDim] = dims;
    if (seqLen !== attentionMask.length) {
      throw new Error(
        `EdgeInfer: Embedding sequence length ${seqLen} does not match attention mask length ${attentionMask.length}.`
      );
    }
    const pooled = new Float32Array(hiddenDim);
    let maskSum = 0;
    for (let t = 0; t < seqLen; t++) {
      if (attentionMask[t] === 0) continue;
      maskSum++;
      for (let d = 0; d < hiddenDim; d++) {
        pooled[d] += embeddings[t * hiddenDim + d];
      }
    }
    if (maskSum > 0) {
      for (let d = 0; d < hiddenDim; d++) {
        pooled[d] /= maskSum;
      }
    }
    return this.l2Normalize(pooled);
  }
  l2Normalize(vec) {
    let norm = 0;
    for (let i = 0; i < vec.length; i++) {
      norm += vec[i] * vec[i];
    }
    norm = Math.sqrt(norm);
    if (norm === 0) return vec;
    const result = new Float32Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
      result[i] = vec[i] / norm;
    }
    return result;
  }
};

// src/matryoshka.ts
function l2Normalize(vector, dimension = vector.length) {
  const output = new Float32Array(dimension);
  if (dimension > vector.length) {
    throw new Error(`Cannot normalize ${dimension} dims from a ${vector.length}-dim vector`);
  }
  let norm = 0;
  for (let i = 0; i < dimension; i++) norm += vector[i] * vector[i];
  norm = Math.sqrt(norm);
  if (norm === 0) return output;
  for (let i = 0; i < dimension; i++) output[i] = vector[i] / norm;
  return output;
}
function truncateAndNormalize(vector, dimension) {
  if (!Number.isInteger(dimension) || dimension < 1) {
    throw new Error("dimension must be a positive integer");
  }
  return l2Normalize(vector, dimension);
}
function quantizeInt8(vector, dimension = vector.length) {
  let maxAbs = 0;
  for (let i = 0; i < dimension; i++) {
    const value = Math.abs(vector[i]);
    if (value > maxAbs) maxAbs = value;
  }
  const scale = maxAbs > 0 ? maxAbs / 127 : 1;
  const data = new Int8Array(dimension);
  for (let i = 0; i < dimension; i++) {
    const value = Math.round(vector[i] / scale);
    data[i] = value > 127 ? 127 : value < -127 ? -127 : value;
  }
  return { data, scale };
}
function dequantizeInt8(data, scale) {
  const output = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) output[i] = data[i] * scale;
  return output;
}
function dot(a, b, dimension) {
  let sum = 0;
  for (let i = 0; i < dimension; i++) sum += a[i] * b[i];
  return sum;
}
var TopKHeap = class {
  constructor(k) {
    this.k = k;
    this.items = [];
    if (k < 1) throw new Error("top-k must be positive");
  }
  push(index, score) {
    if (this.items.length < this.k) {
      this.items.push({ index, score });
      if (this.items.length === this.k) this.heapify();
      return;
    }
    if (score > this.items[0].score) {
      this.items[0] = { index, score };
      this.siftDown(0);
    }
  }
  heapify() {
    for (let i = Math.floor(this.items.length / 2) - 1; i >= 0; i--) this.siftDown(i);
  }
  siftDown(start) {
    let index = start;
    const length = this.items.length;
    for (; ; ) {
      const left = index * 2 + 1;
      const right = left + 1;
      let smallest = index;
      if (left < length && this.items[left].score < this.items[smallest].score) smallest = left;
      if (right < length && this.items[right].score < this.items[smallest].score) smallest = right;
      if (smallest === index) break;
      [this.items[index], this.items[smallest]] = [this.items[smallest], this.items[index]];
      index = smallest;
    }
  }
  values() {
    return [...this.items].sort((a, b) => b.score - a.score);
  }
};
var MemoryVectorStore = class {
  constructor() {
    this.records = [];
  }
  async add(records) {
    this.records.push(...records);
  }
  async getAll() {
    return this.records.slice();
  }
  async clear() {
    this.records = [];
  }
  async count() {
    return this.records.length;
  }
};
var IndexedDbVectorStore = class {
  constructor(dbName = "edgeinfer-matryoshka", storeName = "vectors") {
    this.dbName = dbName;
    this.storeName = storeName;
    this.dbPromise = null;
  }
  open() {
    if (this.dbPromise) return this.dbPromise;
    if (typeof indexedDB === "undefined") {
      return Promise.reject(new Error("IndexedDB is unavailable in this environment"));
    }
    this.dbPromise = new Promise((resolve, reject) => {
      const request = indexedDB.open(this.dbName, 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(this.storeName)) {
          db.createObjectStore(this.storeName, { keyPath: "id" });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error("IndexedDB open failed"));
    });
    return this.dbPromise;
  }
  async add(records) {
    const db = await this.open();
    await new Promise((resolve, reject) => {
      const transaction = db.transaction(this.storeName, "readwrite");
      const store = transaction.objectStore(this.storeName);
      for (const record of records) {
        const stored = {
          id: record.id,
          text: record.text,
          metadata: record.metadata,
          embedding: record.embedding.slice().buffer
        };
        store.put(stored);
      }
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("IndexedDB write failed"));
      transaction.onabort = () => reject(transaction.error ?? new Error("IndexedDB write aborted"));
    });
  }
  async getAll() {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(this.storeName, "readonly");
      const store = transaction.objectStore(this.storeName);
      const request = store.getAll();
      request.onsuccess = () => {
        const records = request.result.map((stored) => ({
          id: stored.id,
          text: stored.text,
          metadata: stored.metadata,
          embedding: new Float32Array(stored.embedding)
        }));
        resolve(records);
      };
      request.onerror = () => reject(request.error ?? new Error("IndexedDB read failed"));
    });
  }
  async clear() {
    const db = await this.open();
    await new Promise((resolve, reject) => {
      const transaction = db.transaction(this.storeName, "readwrite");
      transaction.objectStore(this.storeName).clear();
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error ?? new Error("IndexedDB clear failed"));
    });
  }
  async count() {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(this.storeName, "readonly");
      const request = transaction.objectStore(this.storeName).count();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error("IndexedDB count failed"));
    });
  }
  close() {
    void this.dbPromise?.then((db) => db.close());
    this.dbPromise = null;
  }
};
var MatryoshkaIndex = class _MatryoshkaIndex {
  constructor(options = {}) {
    this.ids = [];
    this.texts = [];
    this.metadata = [];
    this.full = new Float32Array(0);
    this.coarse = new Int8Array(0);
    this.scales = new Float32Array(0);
    this.size = 0;
    this.dimensions = options.dimensions ?? 768;
    this.coarseDimension = options.coarseDimension ?? 64;
    this.refineTopK = options.refineTopK ?? 50;
    this.store = options.store;
    if (this.coarseDimension > this.dimensions) {
      throw new Error("coarseDimension cannot exceed dimensions");
    }
  }
  get count() {
    return this.size;
  }
  async build(records, { persist = true } = {}) {
    if (records.length === 0) throw new Error("At least one record is required");
    for (const record of records) {
      if (record.embedding.length !== this.dimensions) {
        throw new Error(
          `Record ${record.id} has ${record.embedding.length} dims; expected ${this.dimensions}`
        );
      }
    }
    this.ids = new Array(records.length);
    this.texts = new Array(records.length);
    this.metadata = new Array(records.length);
    this.full = new Float32Array(records.length * this.dimensions);
    this.coarse = new Int8Array(records.length * this.coarseDimension);
    this.scales = new Float32Array(records.length);
    this.size = records.length;
    for (let row = 0; row < records.length; row++) {
      const record = records[row];
      const normalized = l2Normalize(record.embedding, this.dimensions);
      this.ids[row] = record.id;
      this.texts[row] = record.text;
      this.metadata[row] = record.metadata;
      this.full.set(normalized, row * this.dimensions);
      const quantized = quantizeInt8(normalized, this.coarseDimension);
      this.coarse.set(quantized.data, row * this.coarseDimension);
      this.scales[row] = quantized.scale;
    }
    if (persist && this.store) {
      await this.store.clear();
      const normalizedRecords = records.map((record, row) => ({
        ...record,
        embedding: this.full.slice(row * this.dimensions, (row + 1) * this.dimensions)
      }));
      await this.store.add(normalizedRecords);
    }
  }
  static async load(store, options = {}) {
    const index = new _MatryoshkaIndex({ ...options, store });
    const records = await store.getAll();
    await index.build(records, { persist: false });
    return index;
  }
  search(query, options = {}) {
    if (this.size === 0) throw new Error("Index is empty; call build() first");
    const topK = options.topK ?? 10;
    const refine = options.refine ?? true;
    const coarseDimension = options.coarseDimension ?? this.coarseDimension;
    if (coarseDimension > this.coarseDimension) {
      throw new Error(
        `coarseDimension ${coarseDimension} exceeds the indexed stride ${this.coarseDimension}`
      );
    }
    const queryFull = l2Normalize(query, this.dimensions);
    const queryCoarse = quantizeInt8(queryFull, coarseDimension);
    const refineTopK = Math.max(
      topK,
      Math.min(this.refineTopK, options.refineTopK ?? this.refineTopK, this.size)
    );
    const heap = new TopKHeap(refineTopK);
    for (let row = 0; row < this.size; row++) {
      const offset = row * this.coarseDimension;
      let sum = 0;
      for (let i = 0; i < coarseDimension; i++) {
        sum += queryCoarse.data[i] * this.coarse[offset + i];
      }
      heap.push(row, sum * this.scales[row]);
    }
    let candidates = heap.values().map((candidate) => ({ ...candidate, coarseScore: candidate.score }));
    if (refine) {
      candidates = candidates.map((candidate) => ({
        ...candidate,
        score: dot(
          queryFull,
          this.full.subarray(
            candidate.index * this.dimensions,
            (candidate.index + 1) * this.dimensions
          ),
          this.dimensions
        )
      })).sort((a, b) => b.score - a.score);
    }
    return candidates.slice(0, topK).map((candidate) => ({
      id: this.ids[candidate.index],
      text: this.texts[candidate.index],
      metadata: this.metadata[candidate.index],
      score: candidate.score,
      coarseScore: candidate.coarseScore
    }));
  }
  exactSearchAtDimension(query, dimension, topK = 10) {
    if (dimension > this.dimensions) throw new Error("dimension exceeds index dimensions");
    const queryNormalized = truncateAndNormalize(query, dimension);
    const scored = [];
    for (let row = 0; row < this.size; row++) {
      const vector = truncateAndNormalize(
        this.full.subarray(row * this.dimensions, (row + 1) * this.dimensions),
        dimension
      );
      scored.push({ index: row, score: dot(queryNormalized, vector, dimension) });
    }
    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }
  recallAtK(queries, groundTruth, dimension, topK = 10) {
    let hits = 0;
    let total = 0;
    for (let q = 0; q < queries.length; q++) {
      const expected = new Set(groundTruth[q].slice(0, topK));
      const candidates = this.exactSearchAtDimension(queries[q], dimension, topK);
      for (const candidate of candidates) {
        if (expected.has(this.ids[candidate.index])) hits++;
      }
      total += Math.min(topK, expected.size);
    }
    return total === 0 ? 0 : hits / total;
  }
  get idList() {
    return this.ids;
  }
};
async function embedMatryoshka(text, dimension, embed) {
  const full = await embed(text);
  return truncateAndNormalize(full, dimension);
}
function createMatryoshkaEmbedder(embed) {
  return (text, dimension = 768) => embedMatryoshka(text, dimension, embed);
}

// src/speculative.ts
var SpeculativeDecoder = class {
  constructor(options) {
    if (options.draft.vocabSize !== options.target.vocabSize) {
      throw new Error("Draft and target models must share a vocabulary size");
    }
    const gamma = options.gamma ?? 5;
    if (!Number.isInteger(gamma) || gamma < 1) {
      throw new Error("gamma must be a positive integer");
    }
    this.draft = options.draft;
    this.target = options.target;
    this.gamma = gamma;
    this.rng = options.rng ?? Math.random;
    this.eosTokenId = options.eosTokenId;
  }
  async generate(prompt, maxNewTokens = 64, { temperature = 1 } = {}) {
    if (prompt.length === 0) throw new Error("prompt must not be empty");
    if (maxNewTokens < 1) throw new Error("maxNewTokens must be positive");
    if (temperature <= 0) throw new Error("temperature must be positive");
    const started = performance.now();
    let draftState = await this.draft.prefill(prompt);
    let targetState = await this.target.prefill(prompt);
    const output = [];
    let draftTokens = 0;
    let acceptedTokens = 0;
    let bonusTokens = 0;
    let rejectedTokens = 0;
    let targetCalls = 0;
    let draftCalls = 0;
    while (output.length < maxNewTokens) {
      const gamma = Math.min(this.gamma, maxNewTokens - output.length);
      const draft = await this.draftBatch(draftState, gamma, temperature, draftCalls);
      draftState = draft.state;
      draftCalls = draft.calls;
      draftTokens += draft.tokens.length;
      const prefixLength = targetState.tokens.length;
      const verification = await this.target.decode(targetState, draft.tokens);
      targetCalls++;
      targetState = verification.state;
      let rejected = false;
      for (let i = 0; i < draft.tokens.length; i++) {
        const token = draft.tokens[i];
        const q = draft.probabilities[i][token];
        const p = probability(verification.logits[i], token, temperature);
        if (this.rng() < Math.min(1, p / q)) {
          output.push(token);
          acceptedTokens++;
          if (token === this.eosTokenId || output.length >= maxNewTokens) break;
          continue;
        }
        const residual = residualDistribution(
          verification.logits[i],
          draft.probabilities[i],
          temperature
        );
        const replacement = sample(residual, this.rng());
        output.push(replacement);
        rejectedTokens++;
        rejected = true;
        const keep = prefixLength + i;
        targetState = this.target.truncate(targetState, keep);
        draftState = this.draft.truncate(draftState, keep);
        const targetAdvance2 = await this.target.decode(targetState, [replacement]);
        targetCalls++;
        targetState = targetAdvance2.state;
        const draftAdvance2 = await this.draft.decode(draftState, [replacement]);
        draftCalls++;
        draftState = draftAdvance2.state;
        break;
      }
      if (rejected) continue;
      if (output.length >= maxNewTokens || output[output.length - 1] === this.eosTokenId) break;
      const bonusDistribution = softmax(
        verification.logits[draft.tokens.length],
        temperature
      );
      const bonus = sample(bonusDistribution, this.rng());
      output.push(bonus);
      bonusTokens++;
      const targetAdvance = await this.target.decode(targetState, [bonus]);
      targetCalls++;
      targetState = targetAdvance.state;
      const draftAdvance = await this.draft.decode(draftState, [bonus]);
      draftCalls++;
      draftState = draftAdvance.state;
      if (bonus === this.eosTokenId) break;
    }
    const elapsedMs = performance.now() - started;
    const stats = {
      outputTokens: output.length,
      draftTokens,
      acceptedTokens,
      bonusTokens,
      rejectedTokens,
      targetCalls,
      draftCalls,
      acceptanceRate: draftTokens === 0 ? 0 : acceptedTokens / draftTokens,
      targetCallsPerToken: output.length === 0 ? 0 : targetCalls / output.length,
      elapsedMs,
      tokensPerSecond: elapsedMs === 0 ? 0 : output.length / elapsedMs * 1e3
    };
    return { tokens: output, stats };
  }
  async draftBatch(state, gamma, temperature, calls) {
    let current = state;
    const tokens = [];
    const probabilities = [];
    const first = await this.draft.decode(current, []);
    calls++;
    let nextDistribution = first.logits[0];
    for (let i = 0; i < gamma; i++) {
      const distribution = softmax(nextDistribution, temperature);
      const token = sample(distribution, this.rng());
      tokens.push(token);
      probabilities.push(distribution);
      const advanced = await this.draft.decode(current, [token]);
      calls++;
      current = advanced.state;
      nextDistribution = advanced.logits[advanced.logits.length - 1];
    }
    return { state: current, tokens, probabilities, calls };
  }
};
function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  const output = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const value = Math.exp((logits[i] - max) / temperature);
    output[i] = value;
    sum += value;
  }
  if (sum === 0) return output;
  for (let i = 0; i < output.length; i++) output[i] /= sum;
  return output;
}
function probability(logits, token, temperature = 1) {
  return softmax(logits, temperature)[token] ?? 0;
}
function sample(distribution, random) {
  let cumulative = 0;
  for (let i = 0; i < distribution.length; i++) {
    cumulative += distribution[i];
    if (random <= cumulative) return i;
  }
  return distribution.length - 1;
}
function residualDistribution(targetLogits, draftProbabilities, temperature = 1) {
  const p = softmax(targetLogits, temperature);
  const q = draftProbabilities;
  const residual = new Float32Array(p.length);
  let sum = 0;
  for (let i = 0; i < p.length; i++) {
    const value = Math.max(0, p[i] - q[i]);
    residual[i] = value;
    sum += value;
  }
  if (sum === 0) return p;
  for (let i = 0; i < residual.length; i++) residual[i] /= sum;
  return residual;
}
var MockLanguageModel = class {
  constructor(policy, vocabSize, latencyMs = 0) {
    this.policy = policy;
    this.vocabSize = vocabSize;
    this.latencyMs = latencyMs;
  }
  async prefill(tokens) {
    await delay(this.latencyMs);
    return { tokens: tokens.slice() };
  }
  async decode(state, tokens) {
    await delay(this.latencyMs);
    const logits = [];
    for (let i = 0; i <= tokens.length; i++) {
      logits.push(this.policy([...state.tokens, ...tokens.slice(0, i)]));
    }
    return { state: { tokens: [...state.tokens, ...tokens] }, logits };
  }
  truncate(state, length) {
    return { ...state, tokens: state.tokens.slice(0, length), cache: void 0 };
  }
};
function delay(ms) {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// src/onnx-lm.ts
var ort3 = __toESM(require("onnxruntime-web"));
var OnnxCausalLM = class {
  constructor(session, vocabSize, options = {}) {
    this.session = session;
    if (!Number.isInteger(vocabSize) || vocabSize < 1) {
      throw new Error("vocabSize must be a positive integer");
    }
    this.vocabSize = vocabSize;
    this.inputIdsName = options.inputIdsName ?? "input_ids";
    this.attentionMaskName = options.attentionMaskName ?? "attention_mask";
    this.positionIdsName = options.positionIdsName;
    this.logitsName = options.logitsName ?? "logits";
  }
  async prefill(tokens) {
    if (tokens.length === 0) throw new Error("prefill requires a non-empty prompt");
    return { tokens: tokens.slice() };
  }
  async decode(state, tokens) {
    const all = [...state.tokens, ...tokens];
    if (all.length === 0) throw new Error("decode requires at least one token");
    if (state.tokens.length === 0) throw new Error("decode requires a prefilled state");
    const feeds = {
      [this.inputIdsName]: new ort3.Tensor(
        "int64",
        BigInt64Array.from(all, (token) => BigInt(token)),
        [1, all.length]
      ),
      [this.attentionMaskName]: new ort3.Tensor(
        "int64",
        BigInt64Array.from({ length: all.length }, () => 1n),
        [1, all.length]
      )
    };
    if (this.positionIdsName) {
      feeds[this.positionIdsName] = new ort3.Tensor(
        "int64",
        BigInt64Array.from(all, (_, index) => BigInt(index)),
        [1, all.length]
      );
    }
    const outputs = await runExclusive(() => this.session.run(feeds));
    const tensor = outputs[this.logitsName];
    if (!tensor) {
      throw new Error(`ONNX model did not return "${this.logitsName}"`);
    }
    const dims = tensor.dims;
    const vocab = dims[dims.length - 1];
    if (vocab !== this.vocabSize) {
      throw new Error(
        `ONNX logits vocabulary ${vocab} does not match configured ${this.vocabSize}`
      );
    }
    const data = tensor.data;
    const seq = all.length;
    const expected = seq * vocab;
    if (data.length < expected) {
      throw new Error(`ONNX logits tensor is too small (${data.length} < ${expected})`);
    }
    const start = state.tokens.length - 1;
    const logits = [];
    for (let i = 0; i <= tokens.length; i++) {
      const position = start + i;
      const offset = dims.length === 3 ? position * vocab : position * vocab;
      logits.push(new Float32Array(data.subarray(offset, offset + vocab)));
    }
    return { state: { tokens: all }, logits };
  }
  truncate(state, length) {
    return { tokens: state.tokens.slice(0, length) };
  }
};

// src/agent-workflow.ts
var AgentWorkflowError = class extends Error {
  constructor(code, message, stepId, options) {
    super(`[${code}] ${message}${stepId ? ` (step: ${stepId})` : ""}`);
    this.name = "AgentWorkflowError";
    this.code = code;
    this.stepId = stepId;
    if (options && "cause" in options) {
      this.cause = options.cause;
    }
  }
};
var AgentWorkflowEngine = class {
  async execute(options) {
    if (!options || !Array.isArray(options.steps) || options.steps.length === 0) {
      throw new AgentWorkflowError("EMPTY_STEPS", "Workflow must contain at least one step");
    }
    const startTime = Date.now();
    let currentContext = { ...options.initialContext };
    const stepResults = [];
    for (const step of options.steps) {
      if (!step || typeof step.id !== "string" || !step.id.trim() || typeof step.run !== "function") {
        throw new AgentWorkflowError(
          "MALFORMED_STEP",
          "Step configuration must have a valid id and run function",
          step?.id
        );
      }
      if (step.condition && !step.condition(currentContext)) {
        continue;
      }
      const maxRetries = typeof step.maxRetries === "number" && step.maxRetries >= 0 ? step.maxRetries : 0;
      const timeoutMs = typeof step.timeoutMs === "number" && step.timeoutMs > 0 ? step.timeoutMs : 6e4;
      let attempt = 0;
      let stepSuccess = false;
      let lastError = null;
      const stepStart = Date.now();
      while (attempt <= maxRetries) {
        try {
          const delta = await this.runWithTimeout(
            () => step.run(Object.freeze({ ...currentContext })),
            timeoutMs,
            step.id
          );
          if (delta && typeof delta === "object") {
            currentContext = { ...currentContext, ...delta };
          }
          stepResults.push({
            stepId: step.id,
            name: step.name || step.id,
            durationMs: Math.max(0, Date.now() - stepStart),
            retries: attempt,
            success: true,
            delta: delta || void 0
          });
          stepSuccess = true;
          break;
        } catch (err) {
          lastError = err;
          attempt++;
        }
      }
      if (!stepSuccess) {
        if (lastError instanceof AgentWorkflowError) {
          throw lastError;
        }
        throw new AgentWorkflowError(
          "MAX_RETRIES_EXCEEDED",
          `Step failed after ${maxRetries + 1} attempt(s): ${lastError instanceof Error ? lastError.message : String(lastError)}`,
          step.id,
          { cause: lastError }
        );
      }
    }
    let leverageReport;
    if (options.leverageEvaluator) {
      try {
        leverageReport = options.leverageEvaluator(
          Object.freeze({ ...currentContext }),
          stepResults
        );
      } catch (err) {
        throw new AgentWorkflowError(
          "LEVERAGE_EVALUATION_FAILED",
          `Leverage evaluation failed: ${err instanceof Error ? err.message : String(err)}`,
          void 0,
          { cause: err }
        );
      }
    }
    return {
      workflowName: options.name || "unnamed-workflow",
      success: true,
      finalContext: currentContext,
      totalDurationMs: Math.max(0, Date.now() - startTime),
      steps: stepResults,
      leverage: leverageReport
    };
  }
  async runWithTimeout(fn, timeoutMs, stepId) {
    let timer = null;
    const timeoutPromise = new Promise((_, reject) => {
      timer = setTimeout(() => {
        reject(
          new AgentWorkflowError(
            "STEP_TIMEOUT",
            `Execution exceeded timeout of ${timeoutMs}ms`,
            stepId
          )
        );
      }, timeoutMs);
    });
    try {
      return await Promise.race([fn(), timeoutPromise]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
};
async function runAgentWorkflow(options) {
  const engine = new AgentWorkflowEngine();
  return engine.execute(options);
}

// src/logistics-compliance.ts
var LogisticsComplianceError = class extends Error {
  constructor(code, message, documentId, field) {
    super(`[${code}] ${message}${documentId ? ` (doc: ${documentId})` : ""}`);
    this.name = "LogisticsComplianceError";
    this.code = code;
    this.documentId = documentId;
    this.field = field;
  }
};
async function computeAuditChecksum(payload) {
  if (typeof globalThis.crypto?.subtle !== "undefined") {
    const encoder = new TextEncoder();
    const data = encoder.encode(payload);
    const hashBuffer = await globalThis.crypto.subtle.digest("SHA-256", data);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    return hashArray.map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  let hash = 2166136261;
  for (let i = 0; i < payload.length; i++) {
    hash ^= payload.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16).padStart(64, "0");
}
var LogisticsCompliancePipeline = class {
  constructor(rules) {
    this.rules = rules ?? [
      {
        ruleId: "global-standard-corridor",
        sanctionedCorridors: ["XX", "ZZ"],
        prohibitedHsPrefixes: ["9301", "9302", "9306"],
        maxHighRiskThreshold: 0.65,
        tolerancePercent: 0.02
      }
    ];
  }
  async validateTradeDocument(doc, options) {
    if (options?.signal?.aborted) {
      throw new LogisticsComplianceError(
        "PROCESSING_TIMEOUT",
        "Compliance validation aborted by signal",
        doc?.id
      );
    }
    if (!doc || !doc.id) {
      throw new LogisticsComplianceError(
        "EMPTY_DOCUMENT",
        "Trade document or document ID is missing",
        doc?.id
      );
    }
    if (!doc.lineItems || doc.lineItems.length === 0) {
      throw new LogisticsComplianceError(
        "EMPTY_DOCUMENT",
        "Trade document must contain at least one line item",
        doc.id,
        "lineItems"
      );
    }
    for (const rule of this.rules) {
      if (rule.sanctionedCorridors?.includes(doc.originCountry) || rule.sanctionedCorridors?.includes(doc.destinationCountry)) {
        throw new LogisticsComplianceError(
          "CORRIDOR_SANCTION_VIOLATION",
          `Trade corridor between ${doc.originCountry} and ${doc.destinationCountry} is restricted`,
          doc.id,
          "corridor"
        );
      }
    }
    const exceptions = [];
    let calculatedTotal = 0;
    for (let i = 0; i < doc.lineItems.length; i++) {
      const item = doc.lineItems[i];
      if (!item.hsCode || !/^\d{4,10}$/.test(item.hsCode.replace(/[.\s]/g, ""))) {
        throw new LogisticsComplianceError(
          "MALFORMED_HS_CODE",
          `Line item ${i + 1} (${item.description}) contains invalid HS code: "${item.hsCode}"`,
          doc.id,
          `lineItems[${i}].hsCode`
        );
      }
      if (item.quantity <= 0 || item.unitPrice < 0) {
        throw new LogisticsComplianceError(
          "INVALID_LINE_ITEMS",
          `Line item ${i + 1} has non-positive quantity (${item.quantity}) or negative price (${item.unitPrice})`,
          doc.id,
          `lineItems[${i}].quantity`
        );
      }
      const cleanedHs = item.hsCode.replace(/[.\s]/g, "");
      for (const rule of this.rules) {
        if (rule.prohibitedHsPrefixes?.some((prefix) => cleanedHs.startsWith(prefix))) {
          exceptions.push({
            code: "PROHIBITED_HS_CODE",
            severity: "human_review_required",
            message: `HS code ${item.hsCode} requires strict dual-use/arms review`,
            field: `lineItems[${i}].hsCode`
          });
        }
      }
      const expectedItemTotal = Math.round(item.quantity * item.unitPrice * 100) / 100;
      if (Math.abs(item.totalAmount - expectedItemTotal) > 0.05) {
        exceptions.push({
          code: "LINE_ITEM_TOTAL_MISMATCH",
          severity: "warning",
          message: `Item amount ${item.totalAmount} does not equal qty * price (${expectedItemTotal})`,
          field: `lineItems[${i}].totalAmount`
        });
      }
      calculatedTotal += item.totalAmount;
    }
    calculatedTotal = Math.round(calculatedTotal * 100) / 100;
    if (Math.abs(calculatedTotal - doc.totalValue) > 0.1) {
      exceptions.push({
        code: "TOTAL_VALUE_DISCREPANCY",
        severity: "critical",
        message: `Sum of line items (${calculatedTotal}) differs from declared total (${doc.totalValue})`,
        field: "totalValue"
      });
    }
    if (doc.totalValue >= 5e5) {
      exceptions.push({
        code: "HIGH_VALUE_CONSIGNMENT",
        severity: "human_review_required",
        message: `Consignment value exceeds standard automated clearance threshold (${doc.totalValue} ${doc.currency})`,
        field: "totalValue"
      });
    }
    let riskScore = 0.05;
    for (const ex of exceptions) {
      if (ex.severity === "critical") riskScore += 0.45;
      else if (ex.severity === "human_review_required") riskScore += 0.35;
      else if (ex.severity === "warning") riskScore += 0.15;
    }
    riskScore = Math.min(1, Math.round(riskScore * 100) / 100);
    const requiresHumanInTheLoop = riskScore >= 0.5 || exceptions.some((e) => e.severity === "human_review_required" || e.severity === "critical");
    const auditPayload = JSON.stringify({
      id: doc.id,
      docType: doc.documentType,
      origin: doc.originCountry,
      dest: doc.destinationCountry,
      total: doc.totalValue,
      itemsCount: doc.lineItems.length,
      riskScore,
      requiresHumanInTheLoop,
      exceptionCount: exceptions.length
    });
    const auditChecksum = await computeAuditChecksum(auditPayload);
    return {
      documentId: doc.id,
      documentType: doc.documentType,
      compliant: exceptions.filter((e) => e.severity === "critical").length === 0,
      riskScore,
      exceptions,
      requiresHumanInTheLoop,
      auditChecksum,
      processedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
  }
  async reconcileInvoiceWithBillOfLading(invoice, bol, options) {
    if (!invoice || !bol) {
      throw new LogisticsComplianceError(
        "EMPTY_DOCUMENT",
        "Both invoice and bill of lading must be provided for reconciliation"
      );
    }
    const tolerance = options?.tolerancePercent ?? 0.02;
    const exceptions = [];
    const valueVariance = Math.round(Math.abs(invoice.totalValue - bol.totalValue) * 100) / 100;
    const allowedValueDelta = invoice.totalValue * tolerance;
    if (valueVariance > allowedValueDelta) {
      exceptions.push({
        code: "VALUE_RECONCILIATION_DISCREPANCY",
        severity: "human_review_required",
        message: `Value discrepancy of ${valueVariance} exceeds ${tolerance * 100}% tolerance`,
        field: "totalValue"
      });
    }
    let weightVarianceKg = 0;
    if (invoice.declaredWeightKg !== void 0 && bol.declaredWeightKg !== void 0) {
      weightVarianceKg = Math.round(Math.abs(invoice.declaredWeightKg - bol.declaredWeightKg) * 100) / 100;
      const allowedWeightDelta = invoice.declaredWeightKg * tolerance;
      if (weightVarianceKg > allowedWeightDelta) {
        exceptions.push({
          code: "WEIGHT_RECONCILIATION_DISCREPANCY",
          severity: "warning",
          message: `Weight variance of ${weightVarianceKg} kg exceeds ${tolerance * 100}% threshold`,
          field: "declaredWeightKg"
        });
      }
    }
    const reconciled = exceptions.filter((e) => e.severity === "human_review_required").length === 0;
    const payload = JSON.stringify({
      inv: invoice.id,
      bol: bol.id,
      valueVariance,
      weightVarianceKg,
      reconciled
    });
    const auditChecksum = await computeAuditChecksum(payload);
    return {
      reconciled,
      invoiceId: invoice.id,
      billOfLadingId: bol.id,
      valueVariance,
      weightVarianceKg,
      exceptions,
      auditChecksum
    };
  }
};
async function validateTradeDocument(doc, options) {
  const pipeline = new LogisticsCompliancePipeline();
  return pipeline.validateTradeDocument(doc, options);
}

// src/deal-underwriting-gate.ts
var DealGateError = class extends Error {
  constructor(code, message) {
    super(`[${code}] ${message}`);
    this.name = "DealGateError";
    this.code = code;
  }
};
function stableDigest(input) {
  let h1 = 2166136261;
  let h2 = 16777619;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 16777619) >>> 0;
    h2 ^= ch + i;
    h2 = Math.imul(h2, 2246822507) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}
async function evaluateClientDealDeployment(request, sourceResolver) {
  if (!request || typeof request !== "object") {
    throw new DealGateError("MALFORMED_INPUT", "UnderwritingRequest must be an object");
  }
  if (!request.dealId?.trim() || !request.clientTenantId?.trim() || !request.workflowTemplateId?.trim()) {
    throw new DealGateError("EMPTY_INPUT", "dealId, clientTenantId, and workflowTemplateId must be non-empty");
  }
  if (!Array.isArray(request.items) || request.items.length === 0) {
    throw new DealGateError("EMPTY_INPUT", "items must be a non-empty array");
  }
  if (typeof sourceResolver !== "function") {
    throw new DealGateError("MALFORMED_INPUT", "sourceResolver must be a function");
  }
  const threshold = request.confidenceThreshold ?? 0.9;
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    throw new DealGateError("MALFORMED_INPUT", "confidenceThreshold must be within (0, 1]");
  }
  let verifiedCount = 0;
  let missingProvenance = false;
  const flaggedMetrics = [];
  const provenanceRefs = [];
  for (const item of request.items) {
    if (!item.metric?.trim() || !item.sourceRef?.trim() || !item.documentId?.trim() || !Number.isFinite(item.predictedValue) || !Array.isArray(item.confirmedRange) || item.confirmedRange.length !== 2 || !Number.isFinite(item.confirmedRange[0]) || !Number.isFinite(item.confirmedRange[1]) || item.confirmedRange[0] > item.confirmedRange[1]) {
      throw new DealGateError("MALFORMED_INPUT", `Malformed line item: ${item?.metric || "unknown"}`);
    }
    let sourceValid;
    try {
      sourceValid = await sourceResolver(item.documentId, item.sourceRef);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new DealGateError("DEPENDENCY_FAILED", `Data room resolver failed for ${item.documentId}: ${msg}`);
    }
    const inBand = item.predictedValue >= item.confirmedRange[0] && item.predictedValue <= item.confirmedRange[1];
    if (sourceValid && inBand) {
      verifiedCount += 1;
      provenanceRefs.push(`${item.documentId}#${item.sourceRef}`);
    } else {
      if (!sourceValid) {
        missingProvenance = true;
      }
      flaggedMetrics.push(item.metric);
    }
  }
  const hitRate = Number((verifiedCount / request.items.length).toFixed(4));
  const approved = Boolean(request.securityReviewed && !missingProvenance && hitRate >= threshold);
  const checksum = stableDigest(
    `${request.dealId}|${request.clientTenantId}|${verifiedCount}|${hitRate}|${provenanceRefs.join(",")}`
  );
  const summary = approved ? `Deal ${request.dealId} cleared deployment (${verifiedCount}/${request.items.length} within band)` : `Deal ${request.dealId} held for review (${flaggedMetrics.length} flagged metrics)`;
  return {
    dealId: request.dealId,
    clientTenantId: request.clientTenantId,
    hitRate,
    verifiedCount,
    flaggedMetrics,
    provenanceRefs,
    approved,
    deterministicChecksum: checksum,
    summary
  };
}

// src/verify-repair.ts
var DEFAULT_INFERENCE_RUBRIC = {
  version: 1,
  passThreshold: 80,
  maxRounds: 3,
  checks: [
    {
      id: "valid_envelope",
      weight: 20,
      threshold: 20,
      description: "Record kind is classify|detect|generate, model is non-empty, and provider is normalized (webgpu|wasm|cpu)."
    },
    {
      id: "normalized_scores",
      weight: 25,
      threshold: 25,
      description: "Classification/detection scores are finite in [0,1], descending (and classify sums near 1); generate tokenIds are non-negative integers."
    },
    {
      id: "clean_labels_and_text",
      weight: 20,
      threshold: 20,
      description: "Labels and generated text are non-empty strings free of leading/trailing whitespace or control characters."
    },
    {
      id: "valid_bbox_geometry",
      weight: 20,
      threshold: 20,
      description: "Detection bboxes [x1,y1,x2,y2] are finite, non-degenerate (x1 < x2, y1 < y2), and within image bounds."
    },
    {
      id: "finite_latency_metadata",
      weight: 15,
      threshold: 15,
      description: "Inference latencyMs is a finite non-negative number."
    }
  ]
};
var VALID_KINDS = /* @__PURE__ */ new Set(["classify", "detect", "generate"]);
var VALID_PROVIDERS = /* @__PURE__ */ new Set(["webgpu", "wasm", "cpu"]);
var CONTROL_CHAR_RE = /[\u0000-\u001F\u007F]/g;
function cleanText(raw) {
  return raw.replace(CONTROL_CHAR_RE, "").trim();
}
function isDirtyText(raw) {
  return raw !== cleanText(raw);
}
function parseFiniteNum(val) {
  if (typeof val === "number") return Number.isFinite(val) ? val : null;
  if (typeof val === "string" && val.trim() !== "") {
    const parsed = Number(val);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}
function deepClone(value) {
  return JSON.parse(JSON.stringify(value));
}
function getBounds(record) {
  const w = typeof record.imageWidth === "number" && Number.isFinite(record.imageWidth) && record.imageWidth > 0 ? record.imageWidth : 1;
  const h = typeof record.imageHeight === "number" && Number.isFinite(record.imageHeight) && record.imageHeight > 0 ? record.imageHeight : 1;
  return { w, h };
}
function evaluateEnvelope(record, issues) {
  let ok = true;
  if (typeof record.kind !== "string" || !VALID_KINDS.has(record.kind)) {
    ok = false;
    issues.push({ checkId: "valid_envelope", code: "UNKNOWN_KIND", field: "kind", message: `Unsupported inference kind: ${String(record.kind)}`, mechanical: false });
  }
  if (typeof record.model !== "string" || cleanText(record.model) === "") {
    ok = false;
    issues.push({ checkId: "valid_envelope", code: "EMPTY_MODEL", field: "model", message: "Model identifier is empty and cannot be guessed.", mechanical: false });
  } else if (isDirtyText(record.model)) {
    ok = false;
    issues.push({ checkId: "valid_envelope", code: "MODEL_WHITESPACE", field: "model", message: "Model identifier contains surrounding whitespace or control characters.", mechanical: true });
  }
  if (record.provider === void 0 || record.provider === null || String(record.provider).trim() === "") {
    ok = false;
    issues.push({ checkId: "valid_envelope", code: "MISSING_PROVIDER", field: "provider", message: "Provider omitted; default to wasm.", mechanical: true });
  } else {
    const rawProv = String(record.provider);
    const normProv = cleanText(rawProv).toLowerCase();
    if (!VALID_PROVIDERS.has(normProv)) {
      ok = false;
      issues.push({ checkId: "valid_envelope", code: "UNKNOWN_PROVIDER", field: "provider", message: `Unknown provider "${rawProv}".`, mechanical: false });
    } else if (rawProv !== normProv) {
      ok = false;
      issues.push({ checkId: "valid_envelope", code: "PROVIDER_CASE_OR_WS", field: "provider", message: `Provider "${rawProv}" needs normalization to "${normProv}".`, mechanical: true });
    }
  }
  return ok;
}
function evaluateScores(record, issues) {
  if (record.kind === "generate") {
    const out = record.output;
    if (!out || typeof out !== "object" || Array.isArray(out)) {
      issues.push({ checkId: "normalized_scores", code: "INVALID_GENERATE_OUTPUT", field: "output", message: "Generation output must be an object with text and tokenIds.", mechanical: false });
      return false;
    }
    if (!Array.isArray(out.tokenIds) || out.tokenIds.length === 0) {
      issues.push({ checkId: "normalized_scores", code: "MISSING_TOKEN_IDS", field: "output.tokenIds", message: "tokenIds array is missing or empty and cannot be invented.", mechanical: false });
      return false;
    }
    let ok2 = true;
    out.tokenIds.forEach((tok, idx) => {
      const n = parseFiniteNum(tok);
      if (n === null || !Number.isInteger(n) || n < 0) {
        ok2 = false;
        issues.push({ checkId: "normalized_scores", code: "INVALID_TOKEN_ID", field: `output.tokenIds[${idx}]`, message: `Token ID "${String(tok)}" is not a non-negative integer.`, mechanical: false });
      } else if (typeof tok === "string") {
        ok2 = false;
        issues.push({ checkId: "normalized_scores", code: "STRING_TOKEN_ID", field: `output.tokenIds[${idx}]`, message: `Token ID "${tok}" is a string and should be coerced to integer.`, mechanical: true });
      }
    });
    return ok2;
  }
  if (!Array.isArray(record.output) || record.kind === "classify" && record.output.length === 0) {
    issues.push({ checkId: "normalized_scores", code: "EMPTY_OR_INVALID_OUTPUT", field: "output", message: "Output array is empty or malformed.", mechanical: false });
    return false;
  }
  let ok = true;
  const numericScores = [];
  record.output.forEach((item, idx) => {
    const row = item;
    const raw = row?.score;
    const num = parseFiniteNum(raw);
    if (num === null || num < -0.05 || num > 1.05) {
      ok = false;
      issues.push({ checkId: "normalized_scores", code: "CORRUPT_SCORE", field: `output[${idx}].score`, message: `Score "${String(raw)}" is corrupted outside [-0.05, 1.05].`, mechanical: false });
      return;
    }
    numericScores.push(num);
    if (typeof raw === "string") {
      ok = false;
      issues.push({ checkId: "normalized_scores", code: "STRING_SCORE", field: `output[${idx}].score`, message: `Score "${raw}" should be coerced to number.`, mechanical: true });
    }
    if (num < 0 || num > 1) {
      ok = false;
      issues.push({ checkId: "normalized_scores", code: "SCORE_CLAMP_DRIFT", field: `output[${idx}].score`, message: `Score ${num} has minor drift outside [0,1] and can be clamped.`, mechanical: true });
    }
  });
  if (numericScores.length === record.output.length) {
    for (let i = 1; i < numericScores.length; i += 1) {
      if (numericScores[i - 1] < numericScores[i]) {
        ok = false;
        issues.push({ checkId: "normalized_scores", code: "UNSORTED_SCORES", field: "output", message: "Output scores are not sorted descending.", mechanical: true });
        break;
      }
    }
    if (record.kind === "classify" && numericScores.length > 0) {
      const clampedSum = numericScores.reduce((acc, s) => acc + Math.min(1, Math.max(0, s)), 0);
      if (clampedSum <= 0) {
        ok = false;
        issues.push({ checkId: "normalized_scores", code: "ZERO_SCORE_SUM", field: "output", message: "Classification scores sum to zero and cannot be normalized.", mechanical: false });
      } else {
        const rawSum = numericScores.reduce((acc, s) => acc + s, 0);
        if (rawSum < 0.99 || rawSum > 1.01) {
          ok = false;
          issues.push({ checkId: "normalized_scores", code: "UNNORMALIZED_SUM", field: "output", message: `Classification scores sum to ${rawSum.toFixed(4)} instead of 1.`, mechanical: true });
        }
      }
    }
  }
  return ok;
}
function evaluateLabelsAndText(record, issues) {
  if (record.kind === "generate") {
    const out = record.output;
    if (!out || typeof out !== "object" || Array.isArray(out) || typeof out.text !== "string") {
      issues.push({ checkId: "clean_labels_and_text", code: "MISSING_TEXT", field: "output.text", message: "Generated text is missing.", mechanical: false });
      return false;
    }
    const cleaned = cleanText(out.text);
    if (cleaned === "") {
      issues.push({ checkId: "clean_labels_and_text", code: "EMPTY_TEXT", field: "output.text", message: "Generated text is empty and cannot be guessed.", mechanical: false });
      return false;
    }
    if (out.text !== cleaned) {
      issues.push({ checkId: "clean_labels_and_text", code: "DIRTY_TEXT", field: "output.text", message: "Generated text contains control characters or surrounding whitespace.", mechanical: true });
      return false;
    }
    return true;
  }
  if (!Array.isArray(record.output)) return false;
  let ok = true;
  record.output.forEach((item, idx) => {
    const label = item?.label;
    if (typeof label !== "string" || cleanText(label) === "") {
      ok = false;
      issues.push({ checkId: "clean_labels_and_text", code: "EMPTY_LABEL", field: `output[${idx}].label`, message: "Item label is missing or empty and cannot be guessed.", mechanical: false });
    } else if (isDirtyText(label)) {
      ok = false;
      issues.push({ checkId: "clean_labels_and_text", code: "DIRTY_LABEL", field: `output[${idx}].label`, message: `Label "${JSON.stringify(label)}" has surrounding whitespace or control characters.`, mechanical: true });
    }
  });
  return ok;
}
function evaluateBboxes(record, issues) {
  if (record.kind !== "detect") return true;
  if (!Array.isArray(record.output)) return false;
  const { w, h } = getBounds(record);
  let ok = true;
  record.output.forEach((item, idx) => {
    const bbox = item?.bbox;
    if (!Array.isArray(bbox) || bbox.length !== 4 || bbox.some((v) => parseFiniteNum(v) === null)) {
      ok = false;
      issues.push({ checkId: "valid_bbox_geometry", code: "MALFORMED_BBOX", field: `output[${idx}].bbox`, message: "BBox must contain 4 finite coordinates.", mechanical: false });
      return;
    }
    const [x1, y1, x2, y2] = bbox.map((v) => parseFiniteNum(v));
    const nx1 = Math.min(Math.max(Math.min(x1, x2), 0), w);
    const nx2 = Math.min(Math.max(Math.max(x1, x2), 0), w);
    const ny1 = Math.min(Math.max(Math.min(y1, y2), 0), h);
    const ny2 = Math.min(Math.max(Math.max(y1, y2), 0), h);
    if (nx1 >= nx2 || ny1 >= ny2) {
      ok = false;
      issues.push({ checkId: "valid_bbox_geometry", code: "DEGENERATE_BBOX", field: `output[${idx}].bbox`, message: `BBox [${x1},${y1},${x2},${y2}] has zero or negative area.`, mechanical: false });
      return;
    }
    if (x1 > x2 || y1 > y2 || x1 < 0 || y1 < 0 || x2 > w || y2 > h || bbox.some((v) => typeof v === "string")) {
      ok = false;
      issues.push({ checkId: "valid_bbox_geometry", code: "BBOX_ORDER_OR_BOUNDS", field: `output[${idx}].bbox`, message: `BBox [${x1},${y1},${x2},${y2}] requires coordinate ordering or clamping to [${w}, ${h}].`, mechanical: true });
    }
  });
  return ok;
}
function evaluateLatency(record, issues) {
  if (record.latencyMs === void 0 || record.latencyMs === null || record.latencyMs === "") {
    issues.push({ checkId: "finite_latency_metadata", code: "MISSING_LATENCY", field: "latencyMs", message: "latencyMs omitted; default to 0.", mechanical: true });
    return false;
  }
  const n = parseFiniteNum(record.latencyMs);
  if (n === null || n < 0) {
    issues.push({ checkId: "finite_latency_metadata", code: "INVALID_LATENCY", field: "latencyMs", message: `latencyMs "${String(record.latencyMs)}" is invalid or negative.`, mechanical: false });
    return false;
  }
  if (typeof record.latencyMs === "string") {
    issues.push({ checkId: "finite_latency_metadata", code: "STRING_LATENCY", field: "latencyMs", message: `latencyMs "${record.latencyMs}" should be coerced to number.`, mechanical: true });
    return false;
  }
  return true;
}
function verifyInferenceOutput(record, rubric = DEFAULT_INFERENCE_RUBRIC) {
  const issues = [];
  const passMap = {
    valid_envelope: evaluateEnvelope(record, issues),
    normalized_scores: evaluateScores(record, issues),
    clean_labels_and_text: evaluateLabelsAndText(record, issues),
    valid_bbox_geometry: evaluateBboxes(record, issues),
    finite_latency_metadata: evaluateLatency(record, issues)
  };
  const checkResults = rubric.checks.map((chk) => {
    const passed = Boolean(passMap[chk.id]);
    return {
      id: chk.id,
      weight: chk.weight,
      threshold: chk.threshold,
      earned: passed ? chk.weight : 0,
      passed
    };
  });
  const score = checkResults.reduce((acc, c) => acc + c.earned, 0);
  return {
    recordId: record.id ?? "unnamed",
    score,
    passThreshold: rubric.passThreshold,
    passed: score >= rubric.passThreshold && checkResults.every((c) => c.earned >= c.threshold),
    checkResults,
    issues
  };
}
function applyMechanicalFixes(record, issues) {
  const fixed = [];
  const mech = new Set(issues.filter((i) => i.mechanical).map((i) => i.code));
  if (mech.has("MODEL_WHITESPACE") && typeof record.model === "string") {
    record.model = cleanText(record.model);
    fixed.push("trimmed model whitespace/control chars");
  }
  if (mech.has("MISSING_PROVIDER")) {
    record.provider = "wasm";
    fixed.push("defaulted missing provider to wasm");
  } else if (mech.has("PROVIDER_CASE_OR_WS") && record.provider !== void 0) {
    record.provider = cleanText(String(record.provider)).toLowerCase();
    fixed.push(`normalized provider to ${record.provider}`);
  }
  if (mech.has("MISSING_LATENCY")) {
    record.latencyMs = 0;
    fixed.push("defaulted missing latencyMs to 0");
  } else if (mech.has("STRING_LATENCY")) {
    const parsed = parseFiniteNum(record.latencyMs);
    if (parsed !== null && parsed >= 0) {
      record.latencyMs = parsed;
      fixed.push("coerced latencyMs string to number");
    }
  }
  if (record.kind === "generate" && record.output && typeof record.output === "object" && !Array.isArray(record.output)) {
    const out = record.output;
    if (mech.has("DIRTY_TEXT") && typeof out.text === "string") {
      out.text = cleanText(out.text);
      fixed.push("trimmed control characters/whitespace from output.text");
    }
    if (mech.has("STRING_TOKEN_ID") && Array.isArray(out.tokenIds)) {
      out.tokenIds = out.tokenIds.map((tok) => {
        const n = parseFiniteNum(tok);
        return typeof tok === "string" && n !== null && Number.isInteger(n) && n >= 0 ? n : tok;
      });
      fixed.push("coerced string tokenIds to integers");
    }
  }
  if ((record.kind === "classify" || record.kind === "detect") && Array.isArray(record.output)) {
    if (mech.has("DIRTY_LABEL")) {
      record.output.forEach((item) => {
        const row = item;
        if (typeof row.label === "string") row.label = cleanText(row.label);
      });
      fixed.push("trimmed control characters/whitespace from labels");
    }
    if (mech.has("STRING_SCORE") || mech.has("SCORE_CLAMP_DRIFT")) {
      record.output.forEach((item) => {
        const row = item;
        const n = parseFiniteNum(row.score);
        if (n !== null && n >= -0.05 && n <= 1.05) {
          row.score = Math.min(1, Math.max(0, n));
        }
      });
      fixed.push("coerced and clamped numeric scores into [0,1]");
    }
    if (record.kind === "classify" && mech.has("UNNORMALIZED_SUM")) {
      const nums = record.output.map((item) => parseFiniteNum(item.score));
      if (nums.every((n) => n !== null && n >= 0 && n <= 1)) {
        const total = nums.reduce((a, b) => a + b, 0);
        if (total > 0) {
          record.output.forEach((item, idx) => {
            item.score = Number((nums[idx] / total).toFixed(6));
          });
          fixed.push("normalized classification score distribution to sum=1");
        }
      }
    }
    if (mech.has("UNSORTED_SCORES")) {
      const sortable = record.output.every((item) => parseFiniteNum(item.score) !== null);
      if (sortable) {
        record.output.sort((a, b) => b.score - a.score);
        fixed.push("sorted outputs by descending score");
      }
    }
    if (record.kind === "detect" && mech.has("BBOX_ORDER_OR_BOUNDS")) {
      const { w, h } = getBounds(record);
      record.output.forEach((item) => {
        const row = item;
        if (!Array.isArray(row.bbox) || row.bbox.length !== 4) return;
        const coords = row.bbox.map((v) => parseFiniteNum(v));
        if (coords.some((v) => v === null)) return;
        const [x1, y1, x2, y2] = coords;
        const nx1 = Math.min(Math.max(Math.min(x1, x2), 0), w);
        const nx2 = Math.min(Math.max(Math.max(x1, x2), 0), w);
        const ny1 = Math.min(Math.max(Math.min(y1, y2), 0), h);
        const ny2 = Math.min(Math.max(Math.max(y1, y2), 0), h);
        if (nx1 < nx2 && ny1 < ny2) {
          row.bbox = [nx1, ny1, nx2, ny2];
        }
      });
      fixed.push(`reordered/clamped bbox coordinates into [0..${w}, 0..${h}]`);
    }
  }
  return fixed;
}
function repairInferenceOutput(record, rubric = DEFAULT_INFERENCE_RUBRIC, maxRounds) {
  const cap = Math.max(1, Math.min(3, maxRounds ?? rubric.maxRounds ?? 3));
  const working = deepClone(record);
  const initialResult = verifyInferenceOutput(working, rubric);
  let current = initialResult;
  const ledger = [];
  for (let round = 1; round <= cap; round += 1) {
    if (current.passed || !current.issues.some((i) => i.mechanical)) {
      break;
    }
    const fixesApplied = applyMechanicalFixes(working, current.issues);
    const nextResult = verifyInferenceOutput(working, rubric);
    const humanReport = nextResult.issues.filter((i) => !i.mechanical).map((i) => `${i.field}: ${i.message}`);
    ledger.push({
      recordId: nextResult.recordId,
      round,
      scoreBefore: current.score,
      scoreAfter: nextResult.score,
      passed: nextResult.passed,
      fixesApplied,
      humanReport
    });
    current = nextResult;
    if (fixesApplied.length === 0) break;
  }
  const finalHumanReport = current.issues.filter((i) => !i.mechanical).map((i) => `${i.field}: ${i.message}`);
  return {
    record: working,
    initialResult,
    finalResult: current,
    passed: current.passed,
    rounds: ledger.length,
    ledger,
    ledgerLines: ledger.map((entry) => JSON.stringify(entry)),
    humanReport: finalHumanReport,
    requiresHumanReview: finalHumanReport.length > 0 || !current.passed
  };
}
function runVerifyRepairBatch(records, rubric = DEFAULT_INFERENCE_RUBRIC) {
  const results = records.map((rec) => repairInferenceOutput(rec, rubric));
  const total = results.length;
  const passedBefore = results.filter((r) => r.initialResult.passed).length;
  const passedAfter = results.filter((r) => r.passed).length;
  const sumBefore = results.reduce((acc, r) => acc + r.initialResult.score, 0);
  const sumAfter = results.reduce((acc, r) => acc + r.finalResult.score, 0);
  const humanReviewCount = results.filter((r) => r.humanReport.length > 0).length;
  const ledgerLines = results.flatMap((r) => r.ledgerLines);
  return {
    total,
    passedBefore,
    passedAfter,
    meanScoreBefore: total > 0 ? Number((sumBefore / total).toFixed(2)) : 0,
    meanScoreAfter: total > 0 ? Number((sumAfter / total).toFixed(2)) : 0,
    humanReviewCount,
    results,
    ledgerLines
  };
}

// src/ci-runner-planner.ts
var CiRunnerPlanError = class extends Error {
  constructor(code, message) {
    super(message);
    this.name = "CiRunnerPlanError";
    this.code = code;
  }
};
var pos = (n) => typeof n === "number" && Number.isFinite(n) && n > 0;
function fnv1aHex(input) {
  let h1 = 2166136261;
  let h2 = 2166136261 ^ 2654435769;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 16777619);
    h2 = Math.imul(h2 ^ ch + i, 16777619);
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}
function validateSpec(spec) {
  if (!spec || typeof spec.pipelineId !== "string" || !spec.pipelineId.trim()) throw new CiRunnerPlanError("EMPTY_INPUT", "pipelineId must be a non-empty string.");
  if (!Array.isArray(spec.jobs) || spec.jobs.length === 0) throw new CiRunnerPlanError("EMPTY_INPUT", "jobs must contain at least one CI job.");
  if (!Array.isArray(spec.runnerPools) || spec.runnerPools.length === 0) throw new CiRunnerPlanError("EMPTY_INPUT", "runnerPools must contain at least one pool.");
  if (!spec.policy || !pos(spec.policy.maxJobDurationSec)) throw new CiRunnerPlanError("MALFORMED_INPUT", "policy.maxJobDurationSec must be > 0.");
  const poolMap = /* @__PURE__ */ new Map();
  for (const pool of spec.runnerPools) {
    if (!pool.name?.trim() || poolMap.has(pool.name)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Invalid or duplicate runner pool '${pool.name}'.`);
    if (!Number.isInteger(pool.maxReplicas) || pool.maxReplicas < 1) throw new CiRunnerPlanError("MALFORMED_INPUT", `Pool '${pool.name}' maxReplicas must be an integer >= 1.`);
    if (!pos(pool.cpuPerRunner) || !pos(pool.memoryGiBPerRunner)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Pool '${pool.name}' CPU and memory must be > 0.`);
    poolMap.set(pool.name, pool);
  }
  const jobMap = /* @__PURE__ */ new Map();
  for (const job of spec.jobs) {
    if (!job.id?.trim() || jobMap.has(job.id)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Invalid or duplicate job id '${job.id}'.`);
    if (!pos(job.estimatedDurationSec) || !pos(job.cpuCores) || !pos(job.memoryGiB)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Job '${job.id}' duration, cpuCores, and memoryGiB must be > 0.`);
    if (!poolMap.has(job.runnerPool)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Job '${job.id}' references unknown runner pool '${job.runnerPool}'.`);
    jobMap.set(job.id, job);
  }
  for (const job of spec.jobs) {
    for (const dep of job.dependsOn) {
      if (!jobMap.has(dep)) throw new CiRunnerPlanError("MALFORMED_INPUT", `Job '${job.id}' depends on unknown job '${dep}'.`);
    }
  }
  return { jobMap, poolMap };
}
function buildWaves(jobMap) {
  const inDegree = /* @__PURE__ */ new Map();
  const dependents = /* @__PURE__ */ new Map();
  for (const job of jobMap.values()) {
    const deps = [...new Set(job.dependsOn)];
    inDegree.set(job.id, deps.length);
    for (const dep of deps) {
      const list = dependents.get(dep) ?? [];
      list.push(job.id);
      dependents.set(dep, list);
    }
  }
  const waves = [];
  let remaining = jobMap.size;
  let ready = [...inDegree.entries()].filter(([, d]) => d === 0).map(([id]) => id).sort();
  while (ready.length > 0) {
    const durationSec = Math.max(...ready.map((id) => jobMap.get(id).estimatedDurationSec));
    waves.push({ index: waves.length, jobIds: ready, durationSec });
    remaining -= ready.length;
    const next = [];
    for (const id of ready) {
      for (const n of dependents.get(id) ?? []) {
        const deg = inDegree.get(n) - 1;
        inDegree.set(n, deg);
        if (deg === 0) next.push(n);
      }
    }
    ready = next.sort();
  }
  if (remaining > 0) throw new CiRunnerPlanError("CYCLE_DETECTED", "CI job graph contains a dependency cycle; break the cycle and retry.");
  return waves;
}
async function planCiPipeline(spec, probeRunner) {
  const { jobMap, poolMap } = validateSpec(spec);
  const waves = buildWaves(jobMap);
  const findings = [];
  const sortedJobs = [...jobMap.values()].sort((a, b) => a.id.localeCompare(b.id));
  for (const job of sortedJobs) {
    const pool = poolMap.get(job.runnerPool);
    if (job.needsSecrets && spec.isForkPullRequest && spec.policy.disallowSecretForkExposure) {
      findings.push({ code: "SECRET_FORK_EXPOSURE", jobId: job.id, message: `Job '${job.id}' accesses secrets on a fork pull request.` });
    }
    if (job.needsSecrets && !pool.ephemeral && spec.policy.requireEphemeralForSecrets) {
      findings.push({ code: "NON_EPHEMERAL_SECRET_RUNNER", jobId: job.id, message: `Job '${job.id}' requires an ephemeral runner pool when using secrets.` });
    }
    if (job.cpuCores > pool.cpuPerRunner || job.memoryGiB > pool.memoryGiBPerRunner || job.usesGpu && !pool.hasGpu) {
      findings.push({ code: "CAPACITY_MISMATCH", jobId: job.id, message: `Job '${job.id}' exceeds resources of pool '${pool.name}'.` });
    }
    if (job.estimatedDurationSec > spec.policy.maxJobDurationSec) {
      findings.push({ code: "DURATION_LIMIT_EXCEEDED", jobId: job.id, message: `Job '${job.id}' duration ${job.estimatedDurationSec}s exceeds policy ${spec.policy.maxJobDurationSec}s.` });
    }
  }
  const peakRunnersByPool = {};
  for (const wave of waves) {
    const counts = {};
    for (const id of wave.jobIds) counts[jobMap.get(id).runnerPool] = (counts[jobMap.get(id).runnerPool] ?? 0) + 1;
    for (const [p, n] of Object.entries(counts)) peakRunnersByPool[p] = Math.max(peakRunnersByPool[p] ?? 0, n);
  }
  const usedPools = Object.keys(peakRunnersByPool).sort();
  for (const poolName of usedPools) {
    let available = poolMap.get(poolName).maxReplicas;
    if (probeRunner) {
      let res;
      try {
        res = await probeRunner(poolName);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        throw new CiRunnerPlanError("PROBE_FAILED", `Runner probe failed for pool '${poolName}': ${msg}. Check runner controller health.`);
      }
      if (!res || !Number.isInteger(res.availableReplicas) || res.availableReplicas < 0) {
        throw new CiRunnerPlanError("PROBE_FAILED", `Runner probe returned invalid availableReplicas for pool '${poolName}'.`);
      }
      available = Math.min(available, res.availableReplicas);
    }
    if (peakRunnersByPool[poolName] > available) {
      findings.push({ code: "POOL_OVER_CAPACITY", jobId: "*", message: `Pool '${poolName}' needs ${peakRunnersByPool[poolName]} parallel runners, only ${available} available.` });
    }
  }
  const serialDurationSec = sortedJobs.reduce((acc, j) => acc + j.estimatedDurationSec, 0);
  const criticalPathSec = waves.reduce((acc, w) => acc + w.durationSec, 0);
  const canonical = JSON.stringify({ pipelineId: spec.pipelineId, waves, peakRunnersByPool: Object.fromEntries(usedPools.map((k) => [k, peakRunnersByPool[k]])), findings });
  return { pipelineId: spec.pipelineId, approved: findings.length === 0, waves, serialDurationSec, criticalPathSec, speedup: Number((serialDurationSec / criticalPathSec).toFixed(2)), peakRunnersByPool, findings, deterministicChecksum: fnv1aHex(canonical) };
}

// src/webgpu/paged-attention-wgsl.ts
var PAGED_ATTENTION_WGSL = (
  /* wgsl */
  `// Paged attention (decode-time), f16 KV cache, f32 accumulation, single layer.
// Layout: KV[block_id][slot][kv_head][head_dim], block_size = 16 (uniform).
// MHA and GQA: query head h reads KV head h / (num_query_heads / num_kv_heads).
//
enable f16;

// One workgroup per query head; 64 invocations. The kernel keeps the running
// max m and denominator l in registers (replicated across threads) and reduces
// q\xB7k with workgroup shared memory. The N x N attention matrix is never
// materialized. Matches scripts/paged_attention_reference.py within
// atol=2e-3 / rtol=2e-2 on the synthetic fixture.
//
// Zero readback by construction: the K and V buffers are declared
// \`storage, read\` and are never mapped, copied, or read back by the host.

struct Params {
  past_len: u32,
  num_query_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  max_seq_len: u32,
  block_size: u32,
  layer: u32,
  num_blocks: u32,
  scale: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query: array<f32>;        // [num_query_heads, head_dim]
@group(0) @binding(2) var<storage, read> key_cache: array<f16>;    // [num_blocks, block_size, num_kv_heads, head_dim]
@group(0) @binding(3) var<storage, read> value_cache: array<f16>;  // same layout as key_cache
@group(0) @binding(4) var<storage, read> block_table: array<u32>;  // [num_blocks]
@group(0) @binding(5) var<storage, read_write> output: array<f32>; // [num_query_heads, head_dim]
@group(0) @binding(6) var<storage, read_write> status: array<u32>; // [1]; 0 = ok, 1 = non-finite score

const MAX_HEAD_DIM: u32 = 128u;
const WORKGROUP_SIZE: u32 = 64u;
const NEG_INF: f32 = -3.0e38;
const F32_MAX: f32 = 3.0e38;

var<workgroup> q_shared: array<f32, MAX_HEAD_DIM>;
var<workgroup> reduce: array<f32, WORKGROUP_SIZE>;
var<workgroup> score_shared: array<f32, 1>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let head = wid.x;
  let head_dim = params.head_dim;
  let kv_head = head / (params.num_query_heads / params.num_kv_heads);

  for (var d = lid; d < head_dim; d += WORKGROUP_SIZE) {
    q_shared[d] = query[head * head_dim + d];
  }
  workgroupBarrier();

  var m: f32 = NEG_INF;
  var l: f32 = 0.0;
  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  let d1 = lid + WORKGROUP_SIZE;

  var p: u32 = 0u;
  loop {
    if (p >= params.past_len) {
      break;
    }
    let logical = p / params.block_size;
    let slot = p % params.block_size;
    let physical = block_table[logical];
    let base = ((physical * params.block_size + slot) * params.num_kv_heads + kv_head) * head_dim;

    var partial: f32 = 0.0;
    var d = lid;
    loop {
      if (d >= head_dim) {
        break;
      }
      partial = partial + q_shared[d] * f32(key_cache[base + d]);
      d = d + WORKGROUP_SIZE;
    }
    reduce[lid] = partial;
    workgroupBarrier();

    var stride: u32 = WORKGROUP_SIZE / 2u;
    loop {
      if (stride == 0u) {
        break;
      }
      if (lid < stride) {
        reduce[lid] = reduce[lid] + reduce[lid + stride];
      }
      workgroupBarrier();
      stride = stride / 2u;
    }

    if (lid == 0u) {
      score_shared[0] = reduce[0] * params.scale;
    }
    workgroupBarrier();
    let s = score_shared[0];
    workgroupBarrier();

    // Reference raises on non-finite scores; the kernel clamps to a status flag.
    let is_nan = s != s;
    let is_inf = abs(s) > F32_MAX;
    let bad = is_nan || is_inf;
    if (bad && lid == 0u) {
      status[0] = 1u;
    }
    let s_safe = select(s, 0.0, bad);

    let new_m = max(m, s_safe);
    let alpha = exp(m - new_m); // underflows to 0 on the first iteration
    let probability = exp(s_safe - new_m);
    l = l * alpha + probability;

    if (lid < head_dim) {
      acc0 = acc0 * alpha + probability * f32(value_cache[base + lid]);
    }
    if (d1 < head_dim) {
      acc1 = acc1 * alpha + probability * f32(value_cache[base + d1]);
    }
    m = new_m;
    workgroupBarrier(); // everyone finished reading score_shared before next iteration
    p = p + 1u;
  }

  var out_index = head * head_dim + lid;
  if (lid < head_dim) {
    if (status[0] != 0u) {
      output[out_index] = 0.0;
    } else if (l == 0.0) {
      output[out_index] = 0.0;
    } else {
      output[out_index] = acc0 / l;
    }
  }
  out_index = head * head_dim + d1;
  if (d1 < head_dim) {
    if (status[0] != 0u) {
      output[out_index] = 0.0;
    } else if (l == 0.0) {
      output[out_index] = 0.0;
    } else {
      output[out_index] = acc1 / l;
    }
  }
}
`
);

// src/webgpu/paged-attention.ts
var PAGED_ATTENTION_BLOCK_SIZE = 16;
var PAGED_ATTENTION_MAX_HEAD_DIM = 128;
var PAGED_ATTENTION_WORKGROUP_SIZE = 64;
var PagedAttentionError = class extends Error {
  constructor(code, message) {
    super(message);
    this.name = "PagedAttentionError";
    this.code = code;
  }
};
var pipelineCache = /* @__PURE__ */ new WeakMap();
async function getPipeline(device) {
  let cached = pipelineCache.get(device);
  if (!cached) {
    cached = (async () => {
      const module2 = device.createShaderModule({ code: PAGED_ATTENTION_WGSL });
      const info = await module2.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === "error");
      if (errors.length > 0) {
        throw new PagedAttentionError(
          "WEBGPU_UNAVAILABLE",
          `paged-attention shader failed to compile: ${errors.map((e) => e.message).join("; ")}`
        );
      }
      return device.createComputePipeline({
        layout: "auto",
        compute: { module: module2, entryPoint: "main" }
      });
    })();
    pipelineCache.set(device, cached);
  }
  return cached;
}
function fail(message) {
  throw new PagedAttentionError("INVALID_PARAMS", message);
}
function float32ToFloat16Bits(values) {
  const out = new Uint16Array(values.length);
  const floatView = new Float32Array(1);
  const intView = new Int32Array(floatView.buffer);
  for (let index = 0; index < values.length; index += 1) {
    floatView[0] = values[index];
    const x = intView[0];
    let bits = x >> 16 & 32768;
    let mantissa = x >> 12 & 2047;
    const exponent = x >> 23 & 255;
    if (exponent < 103) {
      out[index] = bits;
      continue;
    }
    if (exponent > 142) {
      bits |= 31744;
      bits |= (exponent === 255 ? 512 : 0) | x >> 13 & 1023;
    } else if (exponent < 113) {
      mantissa |= 2048;
      bits |= (mantissa >> 114 - exponent) + (mantissa >> 113 - exponent & 1);
    } else {
      bits |= exponent - 112 << 10 | mantissa >> 1;
      bits += mantissa & 1;
    }
    out[index] = bits;
  }
  return out;
}
async function runPagedAttention(params) {
  const {
    device,
    layer,
    pastLen,
    numQueryHeads,
    numKvHeads,
    headDim,
    maxSeqLen,
    blockSize = PAGED_ATTENTION_BLOCK_SIZE,
    query,
    keyCache,
    valueCache,
    blockTable
  } = params;
  if (!device) fail("device is required");
  if (blockSize !== PAGED_ATTENTION_BLOCK_SIZE) fail(`blockSize must be ${PAGED_ATTENTION_BLOCK_SIZE}`);
  if (!Number.isInteger(headDim) || headDim < 1 || headDim > PAGED_ATTENTION_MAX_HEAD_DIM) {
    fail(`headDim must be an integer in [1, ${PAGED_ATTENTION_MAX_HEAD_DIM}]`);
  }
  if (!Number.isInteger(numQueryHeads) || numQueryHeads < 1) fail("numQueryHeads must be >= 1");
  if (!Number.isInteger(numKvHeads) || numKvHeads < 1) fail("numKvHeads must be >= 1");
  if (numQueryHeads % numKvHeads !== 0) fail("numQueryHeads must be a multiple of numKvHeads");
  if (!Number.isInteger(maxSeqLen) || maxSeqLen < 1) fail("maxSeqLen must be >= 1");
  if (!Number.isInteger(pastLen) || pastLen < 0 || pastLen > maxSeqLen) {
    fail("pastLen must be an integer in [0, maxSeqLen]");
  }
  if (!Number.isInteger(layer) || layer < 0) fail("layer must be >= 0");
  const numBlocks = Math.ceil(maxSeqLen / blockSize);
  const scale = params.scale ?? 1 / Math.sqrt(headDim);
  if (!Number.isFinite(scale)) fail("scale must be finite");
  const expectedQuery = numQueryHeads * headDim;
  if (query.length !== expectedQuery) fail(`query must have ${expectedQuery} elements`);
  const expectedLayer = numBlocks * blockSize * numKvHeads * headDim;
  if (keyCache.length !== expectedLayer) fail(`keyCache must have ${expectedLayer} elements`);
  if (valueCache.length !== expectedLayer) fail(`valueCache must have ${expectedLayer} elements`);
  if (blockTable.length !== numBlocks) fail(`blockTable must have ${numBlocks} entries`);
  const seen = new Set(blockTable);
  if (seen.size !== numBlocks || [...seen].some((id) => id < 0 || id >= numBlocks)) {
    fail("blockTable must be a permutation of physical block ids");
  }
  const outSize = expectedQuery * 4;
  if (pastLen === 0) {
    return { output: new Float32Array(expectedQuery) };
  }
  if (!device.features?.has?.("shader-f16")) {
    throw new PagedAttentionError(
      "WEBGPU_UNAVAILABLE",
      "shader-f16 is required for the paged-attention f16 KV cache"
    );
  }
  const pipeline = await getPipeline(device);
  const keyBits = float32ToFloat16Bits(keyCache);
  const valueBits = float32ToFloat16Bits(valueCache);
  const qBuffer = device.createBuffer({ size: expectedQuery * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const kBuffer = device.createBuffer({ size: expectedLayer * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const vBuffer = device.createBuffer({ size: expectedLayer * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const tableBuffer = device.createBuffer({ size: numBlocks * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outBuffer = device.createBuffer({ size: outSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const statusBuffer = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const uniformBuffer = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const outRead = device.createBuffer({ size: outSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const statusRead = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  device.queue.writeBuffer(qBuffer, 0, query.buffer);
  device.queue.writeBuffer(kBuffer, 0, keyBits.buffer);
  device.queue.writeBuffer(vBuffer, 0, valueBits.buffer);
  device.queue.writeBuffer(tableBuffer, 0, blockTable.buffer);
  device.queue.writeBuffer(statusBuffer, 0, new Uint32Array([0]).buffer);
  const uniforms = new ArrayBuffer(48);
  const u32 = new Uint32Array(uniforms);
  const f32 = new Float32Array(uniforms);
  u32[0] = pastLen;
  u32[1] = numQueryHeads;
  u32[2] = numKvHeads;
  u32[3] = headDim;
  u32[4] = maxSeqLen;
  u32[5] = blockSize;
  u32[6] = layer;
  u32[7] = numBlocks;
  f32[8] = scale;
  device.queue.writeBuffer(uniformBuffer, 0, uniforms);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: qBuffer } },
      { binding: 2, resource: { buffer: kBuffer } },
      { binding: 3, resource: { buffer: vBuffer } },
      { binding: 4, resource: { buffer: tableBuffer } },
      { binding: 5, resource: { buffer: outBuffer } },
      { binding: 6, resource: { buffer: statusBuffer } }
    ]
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(numQueryHeads);
  pass.end();
  encoder.copyBufferToBuffer(outBuffer, 0, outRead, 0, outSize);
  encoder.copyBufferToBuffer(statusBuffer, 0, statusRead, 0, 4);
  device.queue.submit([encoder.finish()]);
  try {
    await outRead.mapAsync(GPUMapMode.READ);
    await statusRead.mapAsync(GPUMapMode.READ);
    const status = new Uint32Array(statusRead.getMappedRange().slice(0))[0];
    const output = new Float32Array(outRead.getMappedRange().slice(0));
    outRead.unmap();
    statusRead.unmap();
    if (status !== 0) {
      throw new PagedAttentionError("NON_FINITE_SCORE", "attention score was non-finite at some position");
    }
    return { output };
  } finally {
    for (const buffer of [qBuffer, kBuffer, vBuffer, tableBuffer, outBuffer, statusBuffer, uniformBuffer, outRead, statusRead]) {
      buffer.destroy();
    }
  }
}

// src/webgpu/kernel-profiler.ts
var TENSOR_REDUCTION_WGSL = (
  /* wgsl */
  `
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) group_id: vec3<u32>
) {
  let tid = local_id.x;
  let idx = global_id.x;
  sdata[tid] = input_data[idx];
  workgroupBarrier();

  var s: u32 = 32u;
  while (s > 0u) {
    if (tid < s) {
      sdata[tid] = sdata[tid] + sdata[tid + s];
    }
    workgroupBarrier();
    s = s >> 1u;
  }

  if (tid == 0u) {
    output_data[group_id.x] = sdata[0];
  }
}
`
);
function calculateKernelThroughput(elements, durationMs, bytesPerElement = 4, flopsPerElement = 2) {
  if (durationMs <= 0 || elements <= 0) {
    return { gflops: 0, bandwidthGBs: 0 };
  }
  const sec = durationMs / 1e3;
  const totalFlops = elements * flopsPerElement;
  const totalBytes = elements * bytesPerElement;
  const gflops = totalFlops / (sec * 1e9);
  const bandwidthGBs = totalBytes / (sec * 1e9);
  return {
    gflops: Number(gflops.toFixed(3)),
    bandwidthGBs: Number(bandwidthGBs.toFixed(3))
  };
}
function cpuReferenceReduction(data) {
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    sum += data[i];
  }
  return sum;
}
// Annotate the CommonJS export names for ESM import in node:
0 && (module.exports = {
  AgentWorkflowEngine,
  AgentWorkflowError,
  AudioProcessor,
  CiRunnerPlanError,
  DEFAULT_INFERENCE_RUBRIC,
  DealGateError,
  EdgeInfer,
  EventEmitter,
  ImageProcessor,
  IndexedDbVectorStore,
  LogisticsComplianceError,
  LogisticsCompliancePipeline,
  MatryoshkaIndex,
  MemoryVectorStore,
  MockLanguageModel,
  ModelCache,
  OnnxCausalLM,
  PAGED_ATTENTION_BLOCK_SIZE,
  PAGED_ATTENTION_MAX_HEAD_DIM,
  PAGED_ATTENTION_WGSL,
  PAGED_ATTENTION_WORKGROUP_SIZE,
  PagedAttentionError,
  RuntimeManager,
  SpeculativeDecoder,
  StreamingAudioBuffer,
  TENSOR_REDUCTION_WGSL,
  Tokenizer,
  calculateKernelThroughput,
  cpuReferenceReduction,
  createMatryoshkaEmbedder,
  dequantizeInt8,
  embedMatryoshka,
  evaluateClientDealDeployment,
  l2Normalize,
  planCiPipeline,
  probability,
  quantizeInt8,
  repairInferenceOutput,
  residualDistribution,
  runAgentWorkflow,
  runPagedAttention,
  runVerifyRepairBatch,
  sample,
  softmax,
  truncateAndNormalize,
  validateTradeDocument,
  verifyInferenceOutput
});
//# sourceMappingURL=index.js.map