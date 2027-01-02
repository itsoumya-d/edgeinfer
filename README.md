<!--
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath
-->

# EdgeInfer

<div align="center">
  <p><strong>EdgeInfer runs small ONNX models inside the browser on WebGPU or WebAssembly, so inference costs nothing per call and user data never leaves the device.</strong></p>

  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Status](https://img.shields.io/badge/status-pre--release-orange.svg)]()
</div>

**[Open the live demo](https://itsoumya-d.github.io/edgeinfer/demo/)**: semantic search that runs all-MiniLM-L6-v2 (23 MB) in your browser tab, with its measured timings, request count and a self-test on the page.

```bash
npm install edgeinfer
```

```js
import { EdgeInfer, MatryoshkaIndex } from 'edgeinfer';

const files = 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main';
const model = await EdgeInfer.load(`${files}/onnx/model_quantized.onnx`, { tokenizerUrl: `${files}/tokenizer.json` });

const texts = ['Reset a forgotten password', 'Track a missing delivery', 'Cancel a membership'];
const records = await Promise.all(texts.map(async (text, i) => ({ id: `${i}`, text, embedding: await model.embed(text) })));
const index = new MatryoshkaIndex({ dimensions: 384 });
await index.build(records);
console.log(index.search(await model.embed("I can't log in anymore"), { topK: 1 }), model.executionProvider);
```

This needs 2.0.1 or later. 2.0.0 rejects BERT's `tokenizer.json` and sends `int32` where the model wants `int64`, so it cannot load this model.

---

> **Pre-release software. No production adopters yet. See [Known Limitations](#known-limitations).**

---

## What is EdgeInfer?

EdgeInfer is a TypeScript library that runs ONNX models in the browser using ONNX Runtime Web, with automatic fallback from WebGPU to WebAssembly SIMD to plain WASM. It includes a Tokenizer, ImageProcessor, and ModelCache for common ML preprocessing tasks.

Real exported symbols: `EdgeInfer`, `EventEmitter`, `ImageProcessor`, `ModelCache`, `RuntimeManager`, `Tokenizer`, plus the retrieval, decoding and helper modules described below.

---

## What's new in v2

- **Two-stage Matryoshka retrieval** with an INT8 coarse scan (`d=64`) and FP32
  re-ranking (`d=768`), persisted in IndexedDB or an in-memory store.
- **Speculative decoding** with `gamma=5` draft tokens verified in one target
  forward pass, residual resampling on rejection, and cache-aware state
  truncation.
- **ONNX Runtime Web causal-LM adapter** (`OnnxCausalLM`) for standard
  `input_ids`/`attention_mask` exports.
- MIT licensed, no license key, 238 tests (`npm test`; they use mock sessions, synthetic weights or synthetic data; the real model runs only in the [demo](https://itsoumya-d.github.io/edgeinfer/demo/)).

## Installation

`npm install edgeinfer` is all a bundler needs. For a page without a build step, or to run from source:

> **EdgeInfer requires `onnxruntime-web` at runtime.** It is a real dependency, not
> bundled: `dist/index.mjs` contains `import * as ort from "onnxruntime-web"`. Because
> that is a *bare module specifier*, a browser cannot resolve it on its own — loading
> `dist/index.mjs` straight from a CDN fails with
> `TypeError: Failed to resolve module specifier "onnxruntime-web"`.
> Use **onnxruntime-web >= 1.21.0**: in 1.17–1.20 the package's root entry point
> registers only the `cpu` and `wasm` execution providers, so requesting `webgpu`
> fails and EdgeInfer silently falls back to WASM.

**Option 1 — jsDelivr CDN (no build step). An import map is required:**
```html
<script type="importmap">
{
  "imports": {
    "onnxruntime-web": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/ort.bundle.min.mjs"
  }
}
</script>
<script type="module">
  import { EdgeInfer } from 'https://cdn.jsdelivr.net/gh/itsoumya-d/edgeinfer@main/dist/index.mjs';
</script>
```
The import map must appear **before** the module script. Without it the import throws.

**Option 2 — Clone and build (bundler resolves onnxruntime-web for you):**
```bash
git clone https://github.com/itsoumya-d/edgeinfer.git
cd edgeinfer
npm install
npm run build
```
Then import from `./dist/index.mjs` or `./dist/index.js`.

**Option 3 — npm, from this repository (`dist/` is committed):** `npm install github:itsoumya-d/edgeinfer`

### Tests and coverage

```bash
npm run build
npm test
npm run test:coverage
```

`test:coverage` runs the Node test suite under c8, remaps the built bundles
back to `src/` through the tsup source maps, and enforces a floor of **80%
lines, 75% branches, and 60% functions**. The local measurement on 2026-11-04
(Node 26.3.0) is **82.99% lines, 84.30% branches, 65.83% functions**. The gate
is a regression check, not a quality claim; `onnx-lm.ts` is the least-covered
module.

---

## Release process

The package metadata is npm-ready (`exports`, `publishConfig.provenance`, `pack:check`). Publishing is tag-driven and requires the repository secret `NPM_TOKEN` with publish rights:

```bash
git tag v2.0.1
git push origin v2.0.1
```

`.github/workflows/release.yml` verifies that the tag matches `package.json`, runs typecheck, tests, build and `npm pack --dry-run`, publishes with npm provenance, and creates a GitHub release.

## Quick Start

```typescript
import { EdgeInfer } from './dist/index.mjs';

// 1. Check WebGPU availability (optional — loads fall back to WASM automatically)
const caps = await EdgeInfer.getCapabilities();
console.log(`Running on: ${caps.provider}`); // 'webgpu' | 'wasm'

// 2. Load a model (URL must return an ONNX binary)
const model = await EdgeInfer.load('https://example.com/models/sentiment.onnx', {
  tokenizerUrl: 'https://example.com/models/tokenizer.json',
});

// 3. Run inference
const result = await model.sentiment('This is great!');
console.log(result); // { label: 'positive', score: 0.98 }

// 4. Release resources
model.dispose();
```

---

## API Reference

### `EdgeInfer` Class

#### `static async load(modelUrl: string, options?: EdgeInferOptions): Promise<EdgeInfer>`
Downloads (and caches via Cache API), then creates an inference session. `options.executionProviders` overrides auto-detection.

#### `static async fromBuffer(buffer: ArrayBuffer, options?: EdgeInferOptions): Promise<EdgeInfer>`
Creates a session from a pre-loaded model buffer. Rejects with `Error` if the buffer is not a valid ONNX model.

#### `static async isWebGPUAvailable(): Promise<boolean>`
Returns `true` if `navigator.gpu` is present and the adapter request succeeds.

#### `static async getCapabilities(): Promise<GPUCapabilities>`
Returns `{ provider, hasWebGPU, hasWebNN, estimatedVRAM, adapterLimits, vramProbe, recommendedQuantization }`. `estimatedVRAM` is the largest single storage buffer the empirical probe actually allocated, not total VRAM.

#### `async predict(inputs, shapes?): Promise<Record<string, Float32Array>>`
Low-level: pass raw typed arrays keyed by ONNX input name, receive raw output tensors.
`shapes` optionally supplies the ONNX tensor shape per input name. Inputs without an
explicit shape default to `[1, data.length]`, which is correct for 2-D sequence inputs
(`input_ids`, `attention_mask`) but **wrong for higher-rank inputs** — a vision model
declaring `pixel_values: [1,3,224,224]` will reject a rank-2 tensor with
`Invalid rank for input`. Pass `shapes` for those:
```js
await model.predict({ pixel_values: chw }, { pixel_values: [1, 3, 224, 224] });
```

Note on input dtype: `classify()`, `embed()` and `sentiment()` select **`tensor(int64)`**
automatically when the ONNX session declares `input_ids` as int64, or when
`int64Inputs: true` is passed at load time; otherwise they use `tensor(int32)`.
`predict()` still accepts either `Int32Array` or `BigInt64Array` directly.

#### `async classify(text: string): Promise<ClassificationResult[]>`
Requires a tokenizer (pass `tokenizerUrl` or `tokenizerConfig` in options, or call `setTokenizer()`). Throws `Error` with a clear message if no tokenizer is configured.

#### `async embed(text: string): Promise<Float32Array>`
Returns an L2-normalized embedding vector from the first model output. Requires tokenizer
and a `float32` output with one of these ONNX shapes:

- `[hidden]` or `[1, hidden]`: already pooled; preserves every embedding dimension.
- `[1, sequence, hidden]`: mean-pools non-masked tokens, then normalizes. The sequence
  length must match the tokenizer's attention mask. An all-masked sequence returns zeros.

Other shapes, batched outputs, non-`float32` outputs, and sequence/mask mismatches throw
clear errors rather than guessing the shape from the flattened array length. Use
`predict()` for model-specific postprocessing; its raw flattened output API is unchanged.

#### `async embedMatryoshka(text: string, dimension: number): Promise<Float32Array>`
Truncates the embedding to `dimension` and re-normalizes (Matryoshka MRL).

#### `async generate(prompt: string, options?: GenerateOptions): Promise<GenerationResult>`
Greedy (`temperature: 0`, default) or temperature-sampled autoregressive decoding.
When the session exposes `present.*` outputs and matching `past_key_values.*` inputs,
those tensors are reused across steps (KV cache). Otherwise the full sequence is
re-run each step.

```typescript
const result = await model.generate('Explain KV caching.', {
  maxNewTokens: 64,
  temperature: 0,
  topK: 0,
  eosTokenId: 2,
});
// result: { text: string, tokenIds: number[] }
```

The decoder must expose a `logits` output (or an output whose name contains
`logits`). Input dtype is selected from ONNX metadata, with `int64Inputs` as an
explicit override.

#### `async *generateStream(prompt, options?): AsyncGenerator<GenerationEvent>`
Yields `{ tokenId, text, index }` as each token is chosen. The KV-cache loop is
the same as `generate()`; an optional `signal` aborts between decode steps.

```typescript
for await (const event of model.generateStream('Explain KV caching.', {
  maxNewTokens: 64,
  signal: controller.signal,
})) {
  process.stdout.write(event.text);
}
```

#### `async chat(messages, options?): Promise<ChatResult>`
Collects a chat completion from `ChatMessage[]` (`system`, `user`, `assistant`).
The default prompt template is `<|role|>content` lines followed by
`<|assistant|>`; pass `chatTemplate` to match the target tokenizer.

#### `async *chatStream(messages, options?): AsyncGenerator<GenerationEvent>`
Streaming form of `chat()`.

#### `async sentiment(text: string): Promise<{ label: string; score: number }>`
Returns `{ label: 'positive'|'negative'|'neutral', score }`. Requires tokenizer.

#### `async classifyImage(imageData: ImageData): Promise<ClassificationResult[]>`
Expects browser `ImageData`. Converts to `Float32Array` via `ImageProcessor`.

#### `async detectObjects(imageData: ImageData): Promise<Detection[]>`
Returns `{ bbox, label, score }[]` for detections above 0.5 confidence.

#### `dispose(): void`
Releases the ONNX session and resets the provider cache.

### `RuntimeManager`

#### `static async detectCapabilities(): Promise<GPUCapabilities>`
In Node.js (no `navigator.gpu`): returns `{ provider: 'wasm', hasWebGPU: false, ... }` without throwing.

#### `static resetCache(): void`
Clears the cached capabilities so the next call re-probes the environment.

### `Tokenizer`

Constructor takes `{ vocab, merges?, specialTokens?, maxLength?, padTokenId?, unkTokenId?, clsTokenId?, sepTokenId?, bpeSpaceMarker? }`. Note: `vocab` is the key — not `vocabulary`.

`encode(text, { addSpecialTokens, maxLength, padding })` returns
`{ inputIds: Int32Array, attentionMask: Int32Array, inputIdsInt64: BigInt64Array, attentionMaskInt64: BigInt64Array }`.
Both dtypes are always produced, so callers can feed either `tensor(int32)` or
`tensor(int64)` models without re-encoding.

When `merges` is present the tokenizer applies rank-ordered BPE merges and
**preserves case by default**; without merges it uses WordPiece and retains the
legacy uncased default. Pass `lowercase: true` to force uncased input, or
`bpeSpaceMarker: '▁' | 'Ġ'` for SentencePiece/byte-level vocabularies. Empty input
returns a single pad token rather than an empty array (which would crash the ONNX
session).

### `ImageProcessor`

`static imageDataToFloat32Array(imageData, options?)` converts an RGBA `ImageData`-like object to a CHW `Float32Array` in `[0,1]` range. Works in Node with a mock `ImageData` struct `{ data: Uint8ClampedArray, width, height }`.

---

## Browser-local retrieval and decoding

### Matryoshka hybrid RAG

`MatryoshkaIndex` stores full FP32 unit vectors and a truncated INT8 view. A
query scans every chunk at 64 dimensions, then re-scores the top 50 candidates
at 768 dimensions. Vectors can be persisted in IndexedDB:

```ts
import { MatryoshkaIndex, IndexedDbVectorStore } from 'edgeinfer';

const store = new IndexedDbVectorStore();
const index = new MatryoshkaIndex({ dimensions: 768, coarseDimension: 64, store });
await index.build(records); // records: { id, text, embedding: Float32Array(768) }[]

const results = index.search(queryEmbedding, { topK: 10 });
```

For a text query, wrap any embedding function:

```ts
import { createMatryoshkaEmbedder } from 'edgeinfer';
const embed = createMatryoshkaEmbedder((text) => engine.embed(text));
const query64 = await embed('refund policy', 64);
```

Synthetic benchmark (100,000 seeded random clustered vectors at 768 dimensions,
20 queries): top-10 hit rate 0.90; Recall@10 rises from 0.725 at `d=64` to
1.000 at `d=768`. These recall values are deterministic and reproduce exactly.
Timings depend on the machine: three runs on a shared 4-vCPU Linux VM (Node 22)
gave build 0.78-1.05 s and coarse scan + re-rank p50 9.0-13.1 ms / p95
22.1-26.8 ms; the committed `bench-matryoshka.json` and `RESULTS.md` record an
earlier run on an Apple Silicon laptop (p50 25.1 ms). This is a synthetic
workload, not an MTEB evaluation and not a measure of embedding quality.
Reproduce with `npm run bench:matryoshka`.

### Speculative decoding

`SpeculativeDecoder` samples `gamma` tokens from a draft `LanguageModel`, asks
the target for one forward pass over those tokens, accepts each token with
probability `min(1, p_target/q_draft)`, resamples from the residual
`max(0, p_target - q_draft)` on rejection, and truncates both model states.
`MockLanguageModel` is included for tests and throughput analysis. `OnnxCausalLM`
adapts a standard causal-LM ONNX session; it recomputes the full sequence per
call, so a cache-aware adapter can implement `LanguageModel.truncate` for KV
caching without changing the decoder.

Mock benchmark (`gamma=5`, draft 0.2 ms/forward, target 2.0 ms/forward):
68.4% acceptance, 0.45 target calls per generated token, and a modeled 1.64x
speedup over target-only decoding. This is an analytical mock result, not a
WebGPU measurement. Reproduce with `npm run bench:speculative`.

## Performance

**No real-model inference has been benchmarked in this repo.** The [demo](https://itsoumya-d.github.io/edgeinfer/demo/) measures a real model on your own device. Every latency, tokens/sec or speedup figure in this repo comes from mock sessions or synthetic data (see above and [RESULTS.md](RESULTS.md)). WebGPU is not available in Node.js; a meaningful benchmark requires a real browser with WebGPU support and a loaded ONNX model. Latency numbers from an earlier README were never reproduced and have been removed. If you have browser benchmark results to contribute, open a PR with your hardware spec, browser version, and methodology.

---

## Known Limitations

- **Pre-release.** 2.0.0 cannot load standard BERT or MiniLM exports; use 2.0.1 or later.
- **WebGPU requires a real browser.** `RuntimeManager.detectCapabilities()` returns `{ provider: 'wasm', hasWebGPU: false }` in Node.js — not an error, just WASM fallback.
- **No WebGPU = WASM execution.** On browsers without WebGPU (Firefox without flag, older Chromium), all inference runs on WASM. This is slower but still functional.
- **Model loading requires fetch.** `EdgeInfer.load()` calls `fetch()`. In Node.js, you need Node 18+ (native fetch) or a polyfill. WASM file loading may also require the `wasm-unsafe-eval` Content-Security-Policy directive in the browser.
- **No text methods without a tokenizer.** `classify()`, `embed()`, `sentiment()` throw a clear `Error` if no tokenizer is configured: `EdgeInfer: No tokenizer configured. Either pass tokenizerUrl/tokenizerConfig...`. This is not a silent hang.
- **Performance claims deleted.** The original README listed latency numbers (`~4ms`, `~25 tokens/sec`) measured on an M2 MacBook with Chrome WebGPU. These cannot be verified in a CI environment with no GPU. The table has been removed.
- **Bundle size claim "< 5KB" is incorrect.** `dist/index.mjs` is about 117 KB unminified (about 30 KB gzipped) as of 2.0.0. `onnxruntime-web` is a real runtime **dependency** (not a peer dependency) and adds ~1.5MB plus the `.wasm` binaries.
- **CDN use needs an import map.** See Installation. `dist/index.mjs` imports the bare specifier `onnxruntime-web`, which browsers cannot resolve unaided.
- **`onnxruntime-web` must be >= 1.21.0** for the WebGPU execution provider to be registered by the root entry point; `package.json` declares `^1.21.0`.
- **`estimatedVRAM` is an allocation probe, not total VRAM.** `RuntimeManager.probeVRAM()` binary-searches the largest single storage buffer the device will allocate, bounded by `adapter.limits.maxBufferSize`, and destroys each buffer immediately. The result is a maximum-tensor-size budget. WebGPU exposes no total-VRAM API, and browser baselines are commonly 256 MiB regardless of the physical card. Failures are read from WebGPU error scopes, because `createBuffer()` does not throw in a browser. The probe is unit-tested with mocked adapters; a real WebGPU measurement is not available in this CI environment. Software (fallback) adapters are not counted as WebGPU.
- **Generation supports cache-aware ONNX exports.** `generate()`, `generateStream()`, `chat()`, and `chatStream()` reuse `present.*` / `past_key_values.*` tensors when the model exposes them. Architectures with a different cache layout need a custom adapter. The loop is unit-tested with a deterministic mock session; no real decoder model is benchmarked in CI.
- **Paged GPUBuffer-resident KV is not implemented.** ONNX Runtime Web owns the tensors it returns; the JS SDK cannot pin `past_key_values` in a `GPUBuffer` with zero CPU readback. A true paged-attention path needs a custom WebGPU transformer kernel, which is outside this ONNX-runtime wrapper. The current path is cache reuse at the ONNX tensor boundary, not a custom paged kernel. See [the WGSL paged-attention design note](docs/wgsl-paged-attention.md) for the buffer layout and the parity gates a future kernel must pass.
- **8-bit models gain little from WebGPU.** ONNX Runtime Web 1.27 has no WebGPU kernel for `MatMulInteger`, so a dynamically quantized model runs its matrix multiplications on the CPU even when `executionProvider` is `webgpu`. Pass `executionProviders: ['wasm']` and compare.
- **One run at a time.** ONNX Runtime Web cannot overlap runs on WebGPU, so EdgeInfer queues them. `Promise.all` over `embed()` is safe but not faster.
- **No quantization.** `recommendedQuantization` is a string hint; EdgeInfer never quantizes weights. Models must be pre-quantized.
- **No GGUF, no speech pipeline.** ONNX only. Audio support is limited to framing and log-mel spectrogram preprocessing (`src/audio-processor.ts`); no Whisper/speech model pipeline exists.
- **Tokenizer covers WordPiece and merge-table BPE.** WordPiece follows the full `BertNormalizer` (control characters, CJK spacing, accents, case). Byte-level pre-tokenization (GPT-2 regex and `Ġ` handling) and full SentencePiece normalization pipelines are not reproduced; supply `bpeSpaceMarker` and a compatible vocabulary. Unsupported normalizers fail rather than silently change token IDs. BPE merges are applied; the earlier "BPE not implemented" note was stale.
- **Downloads have per-transfer deadlines, not whole-load deadlines.** Model/tokenizer headers and bodies default to 120 seconds each and support cancellation. Runtime initialization and inference are not covered. Partial HTTP model responses are rejected; range assembly is not implemented.
- **No production adopters yet.** APIs may change without notice.

---

## Competitor Comparison

| Feature | EdgeInfer | TensorFlow.js | Transformers.js |
|---|---|---|---|
| Core Engine | ONNX Runtime Web | Custom / WebGL | ONNX Runtime Web |
| WebGPU Support | First-class | Experimental | First-class |
| npm availability | Published (use 2.0.1 or later) | Published | Published |
| Production-ready | Pre-release | Yes | Yes |

---

## Agentic Workflow Execution Engine

`edgeinfer` provides a lightweight, typed agentic workflow execution engine (`AgentWorkflowEngine`, `runAgentWorkflow`) designed for on-device and edge AI pipelines. It coordinates multi-step agent reasoning, tool dispatching, conditional execution, and quality/leverage evaluation with per-step timeouts and retries.

### Example

```typescript
import { runAgentWorkflow, AgentWorkflowError } from 'edgeinfer';

interface ReviewContext {
  task: string;
  plan?: string[];
  reviewed?: boolean;
}

const report = await runAgentWorkflow<ReviewContext>({
  name: 'code-review-pipeline',
  initialContext: { task: 'Verify boundary checks' },
  steps: [
    {
      id: 'plan',
      name: 'Plan Verification',
      run: async (ctx) => ({
        plan: ['Inspect null inputs', 'Verify timeout boundaries', 'Confirm error handling']
      })
    },
    {
      id: 'verify',
      name: 'Execute Verification',
      maxRetries: 2,
      timeoutMs: 5000,
      run: async (ctx) => ({
        reviewed: true
      })
    }
  ],
  leverageEvaluator: (ctx, steps) => ({
    score: 0.95,
    highLeverage: true,
    rationale: 'Fully autonomous verification with zero manual intervention'
  })
});

console.log(report.success); // true
console.log(report.finalContext.reviewed); // true
```

### Limits
- Execution runs entirely in-process without external distributed message queues.
- State mutation is immutably passed through return deltas; direct in-place mutation of the frozen context is rejected.

---

## Autonomous Trade Document & Logistics Compliance Engine

`edgeinfer` provides a typed, deterministic compliance and document verification pipeline (`LogisticsCompliancePipeline`, `validateTradeDocument`) for processing global supply chain records—such as commercial invoices, bills of lading, and customs declarations.

Features:
- **Multi-Corridor Document Validation**: Performs automated checks across origin/destination pairs, validating tariff classifications (HS codes), prohibited goods prefixes, and total sum mathematical integrity.
- **Reconciliation Engine**: Reconciles commercial invoices with carrier bills of lading, identifying weight and value discrepancies with configurable tolerance bands (default 2%).
- **Deterministic Cryptographic Audit Records**: Every validation and reconciliation generates a SHA-256 cryptographic audit checksum over canonical JSON payloads, providing a tamper-evident audit trail.
- **Human-in-the-Loop Risk Gating**: Scores consignment risk (0.0 to 1.0) and automatically flags high-value consignments or dual-use goods for operator review before final release.

### Runnable Example

```typescript
import { LogisticsCompliancePipeline } from 'edgeinfer';

const pipeline = new LogisticsCompliancePipeline();

const audit = await pipeline.validateTradeDocument({
  id: 'INV-2026-EU-01',
  documentType: 'commercial_invoice',
  originCountry: 'NL',
  destinationCountry: 'DE',
  currency: 'EUR',
  totalValue: 1250.50,
  exporter: 'Rotterdam Logistics B.V.',
  importer: 'Frankfurt Distribution GmbH',
  lineItems: [
    {
      description: 'Precision industrial valves',
      hsCode: '8481.80.90',
      quantity: 10,
      unitPrice: 100.00,
      totalAmount: 1000.00,
    },
    {
      description: 'High-tensile sealing gaskets',
      hsCode: '40169300',
      quantity: 50,
      unitPrice: 5.01,
      totalAmount: 250.50,
    },
  ],
});

console.log(audit.compliant); // true
console.log(audit.requiresHumanInTheLoop); // false
console.log(audit.auditChecksum); // 64-character SHA-256 string
```

### Limitations
- Statutory trade corridor lists and tariff rules are evaluated locally in-process; live governmental single-window API integration (e.g., ATLAS, ACE, Douane) requires external network adapters.
- OCR text extraction from raw scanned PDF/TIFF files must occur upstream before passing structured line items to the validator.

---

### Client Deal Underwriting & Provenance Gate

`evaluateClientDealDeployment` (`src/deal-underwriting-gate.ts`) validates client workflow outputs against confirmed transaction confidence ranges, verifies data-room source provenance asynchronously, enforces security review gates, and generates deterministic audit checksums before release.

```ts
import { evaluateClientDealDeployment } from 'edgeinfer';

const report = await evaluateClientDealDeployment(
  {
    dealId: 'deal-01',
    clientTenantId: 'fund-alpha',
    workflowTemplateId: 'ic-memo-v2',
    securityReviewed: true,
    items: [
      { metric: 'cap_rate', predictedValue: 0.055, confirmedRange: [0.05, 0.06], sourceRef: 'cell:D14', documentId: 'om.pdf' },
    ],
  },
  async () => true,
);
console.log(report.approved, report.hitRate, report.deterministicChecksum);
```

#### Limits
- Deterministic range and provenance checks operate over structured numerical metrics; PDF/Excel ingestion and OCR extraction happen upstream via document connectors.

---

### Inference Output Verify-and-Repair Loop

`verifyInferenceOutput` and `repairInferenceOutput` (`src/verify-repair.ts`, exported from `src/index.ts`) score inference records from 0 to 100 against [`rubric.json`](rubric.json), repair only mechanical defects (provider casing/defaults, trailing control characters/whitespace, string numeric coercion, minor `[0, 1]` score clamp drift, distribution normalization/sorting, and reversed/out-of-bounds bbox clamping) for up to 3 ledgered JSONL rounds, and isolate non-mechanical faults (empty model/labels/text, corrupt scores, zero-area bboxes, negative latency) in `humanReport` without guessing.

#### Rubric (`rubric.json`, pass threshold: 80 / 100, max rounds: 3)

| Check ID | Weight | Threshold | Scope |
|---|---:|---:|---|
| `valid_envelope` | 20 | 20 | `kind` in `classify\|detect\|generate`, non-empty `model`, normalized `provider` (`webgpu\|wasm\|cpu`) |
| `normalized_scores` | 25 | 25 | Finite `[0, 1]` descending scores (and `classify` sum near `1`) or non-negative integer `tokenIds` |
| `clean_labels_and_text` | 20 | 20 | Non-empty labels and generated `text` free of whitespace/control padding |
| `valid_bbox_geometry` | 20 | 20 | Finite non-degenerate `[x1, y1, x2, y2]` (`x1 < x2`, `y1 < y2`) inside image bounds |
| `finite_latency_metadata` | 15 | 15 | Finite non-negative `latencyMs` |

#### Before / After Measurement

Measured locally on the fixed 12-case fixture [`scripts/fixtures/inference-eval.json`](scripts/fixtures/inference-eval.json):

```bash
npm run build
node scripts/verify-repair.mjs --input scripts/fixtures/inference-eval.json --rubric rubric.json --verify-only
node scripts/verify-repair.mjs --input scripts/fixtures/inference-eval.json --rubric rubric.json --ledger /tmp/edgeinfer-repair.jsonl
```

- **Before (`--verify-only`, no repair loop):** `2/12` passing, mean rubric score `43.33`
- **After (`verify-and-repair`, <= 3 rounds):** `10/12` passing, mean rubric score `91.67` (`8` JSONL ledger rounds written; `2` non-mechanical fault cases isolated in `humanItems` and left untouched)
- **Single-record before / after example (`eval-04` detect):**
  - Before (`score: 20/100`): `provider: " WebGPU "`, `latencyMs: "9.5"`, `score: "0.84"`, `bbox: [-0.1, 0.8, 1.25, 0.2]`
  - After round 1 (`score: 100/100`): `provider: "webgpu"`, `latencyMs: 9.5`, `score: 0.84`, `bbox: [0, 0.2, 1, 0.8]`

## CI/CD Pipeline and Self-Hosted Runner Planner

`planCiPipeline(spec, probeRunner?)` validates a CI job DAG, checks runner security and resource guardrails (`SECRET_FORK_EXPOSURE`, `NON_EPHEMERAL_SECRET_RUNNER`, `CAPACITY_MISMATCH`, `DURATION_LIMIT_EXCEEDED`, `POOL_OVER_CAPACITY`), computes parallel execution waves and peak runner demand per pool, and returns a deterministic 16-hex-character checksum. Zero runtime dependencies; browser- and Node-safe.

```bash
npm run build
node -e '
import("./dist/index.mjs").then(async ({ planCiPipeline }) => {
  const plan = await planCiPipeline({
    pipelineId: "polyglot-ci-v1",
    policy: { maxJobDurationSec: 300, requireEphemeralForSecrets: true, disallowSecretForkExposure: true },
    runnerPools: [{ name: "cpu-ephemeral", maxReplicas: 4, cpuPerRunner: 8, memoryGiBPerRunner: 16, ephemeral: true }],
    jobs: [
      { id: "lint", dependsOn: [], estimatedDurationSec: 60, cpuCores: 2, memoryGiB: 4, runnerPool: "cpu-ephemeral" },
      { id: "unit-ts", dependsOn: [], estimatedDurationSec: 120, cpuCores: 4, memoryGiB: 8, runnerPool: "cpu-ephemeral" },
      { id: "unit-py", dependsOn: [], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: "cpu-ephemeral" },
      { id: "integration", dependsOn: ["unit-ts", "unit-py"], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: "cpu-ephemeral" },
      { id: "build", dependsOn: ["lint"], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: "cpu-ephemeral" },
      { id: "release", dependsOn: ["integration", "build"], estimatedDurationSec: 30, cpuCores: 2, memoryGiB: 4, runnerPool: "cpu-ephemeral", needsSecrets: true }
    ]
  });
  console.log({ serial: plan.serialDurationSec, criticalPath: plan.criticalPathSec, speedup: plan.speedup, waves: plan.waves.length });
});
'
```

- **Before (serial, unvalidated):** `480 s` wall-clock, `0 / 5` policy/capacity defects caught on the faulted test case.
- **After (`planCiPipeline`):** `240 s` critical-path wall-clock (`2x` speedup across 3 waves, peak 3 runners on `cpu-ephemeral`), `5 / 5` policy/capacity defects caught.
- **Limits:** In-memory planning only; does not apply Kubernetes manifests, trigger GitHub Actions runs, or account for cache-hit duration estimates yet.

## 📄 License

**[MIT](LICENSE)** — free to use, copy, modify, merge, publish, distribute, sublicense, and sell,
including in commercial and closed-source products. Keep the copyright and permission notice.

Contributions are accepted under the MIT License.


### Bounded downloads and tokenizer casing

`EdgeInfer.load(url, { signal, downloadTimeoutMs })` passes cancellation and a
per-transfer deadline to model and tokenizer downloads. `ModelCache.getModel`
accepts these options as its third argument and `Tokenizer.fromUrl` as its second.
The default is 120,000 ms per transfer, including response headers and the full
body. Use a finite positive value no larger than 2,147,483,647 ms. This is not an
inference/session-creation timeout. A tokenizer failure or cancellation after
session creation releases the session. Browser Cache API operations cannot be
physically cancelled, but callers still receive cancellation and no partial
network body is committed; an already-started complete cache write may finish.

The tokenizer goes through the same Cache API store as the model, so a second
visit downloads neither. If the browser refuses the cache (private window, full
disk) the load still succeeds. `onProgress` reports
`{ url, loaded, total, fromCache, done }` for each file, and
`model.providerFailures` lists providers that were tried and why they failed.

WordPiece tokenization remains lowercase by default. Set `lowercase: false` in
`TokenizerConfig` to preserve case. Loaded HuggingFace JSON supports an explicit
null normalizer (identity), `Lowercase`, or a complete `BertNormalizer`
(`clean_text`, `handle_chinese_chars`, `strip_accents`, `lowercase`), which is what
BERT and MiniLM models ship. `Tokenizer.fromJSON` takes an already-parsed file.
Other normalizers are rejected, not silently approximated. Omitted normalizers
retain the legacy lowercase default. Merge-table BPE is implemented; full
HuggingFace tokenizer compatibility is not.

## Native core (Rust)

`rust/repair_inference_output` is the Rust version of `repairInferenceOutput` in `src/verify-repair.ts`. It verifies inference records against the five-check rubric, applies bounded mechanical repairs (up to 3 rounds), emits JSONL audit lines, and flags unresolved issues for human review using only the Rust standard library.

Why native: It runs without a Node runtime, enforces `#![forbid(unsafe_code)]`, and uses checked `i64` arithmetic so score or round overflow is a typed error.

Run its tests: `cd rust && cargo test --all`

Parity: the Rust code and the original give the same answer on all 15 cases of `fixtures/repair_inference_output.json`, which `scripts/native_fixtures.mjs` writes by running the original.

## 3-Way Invoice Match Gate (`src/invoice-match-gate.ts`)

After this, engineers can verify extracted invoice records against purchase orders and goods receipts using integer minor-unit math and basis-point tolerances with `npm run build && node --test tests/invoice-match-gate.test.mjs` (or `matchInvoiceThreeWay(invoice, { purchaseOrder, erpLoader, priceToleranceBps, seenInvoiceIds })`).

Flags `duplicate_invoice`, `vendor_mismatch`, `po_mismatch`, `currency_mismatch`, `qty_exceeds_ordered`, `qty_exceeds_received`, `price_variance`, and `total_mismatch`; wraps `erpLoader` failures or missing POs as `InvoiceMatchError('SOURCE_ERROR')`.

Measured on the 8-case suite (`evaluateInvoiceMatchSuite`): `0 / 8` before (`matchInvoiceThreeWay is not a function`) -> **`8 / 8` classified** (`1` approve, `7` hold; `6 / 6` tests passing, zero new dependencies). Limits: validates single-line invoice records offline without connecting to live ERP systems or running OCR extraction.
