import * as ort from 'onnxruntime-web';

interface ModelOptions {
    executionProviders?: string[];
    cacheName?: string;
    forceDownload?: boolean;
}
interface ClassificationResult {
    label: string;
    score: number;
}
interface Detection {
    bbox: [number, number, number, number];
    label: string;
    score: number;
}

declare class EventEmitter {
    private listeners;
    on(event: string, callback: Function): void;
    emit(event: string, ...args: any[]): void;
}

/** One progress report for one file. `loaded` counts bytes after any content decoding. */
interface DownloadProgress {
    url: string;
    loaded: number;
    /** From Content-Length. Undefined when the server does not send a usable one. */
    total?: number;
    /** True when the bytes came from the Cache API and nothing was downloaded. */
    fromCache: boolean;
    /** True on the last report for this file. */
    done: boolean;
}
/** Per-transfer options; covers response headers and the entire response body. */
interface DownloadOptions {
    signal?: AbortSignal;
    /** Default 120 seconds per model/tokenizer transfer, not an inference timeout. */
    downloadTimeoutMs?: number;
    /** Called while a file downloads, and once with `fromCache: true` on a cache hit. */
    onProgress?: (progress: DownloadProgress) => void;
}

declare class ModelCache extends EventEmitter {
    private cacheName;
    constructor(cacheName?: string);
    /**
     * Fetch a file, or return it from the Cache API. The cache is an optimisation:
     * when the browser refuses it (private windows, full disk, blocked storage)
     * the download still succeeds and a `cacheError` event is emitted.
     */
    getModel(url: string, forceDownload?: boolean, options?: DownloadOptions): Promise<ArrayBuffer>;
}

interface VRAMProbeResult {
    available: boolean;
    /** Largest single storage buffer the device actually allocated. */
    maxAllocationBytes: number;
    testedAllocations: number[];
    failedAllocationBytes: number | null;
    adapterLimits: {
        maxBufferSize: number;
        maxStorageBufferBindingSize: number;
    };
    deviceCreated: boolean;
    probe: 'empirical' | 'limits' | 'unavailable';
}
interface VRAMProbeOptions {
    startBytes?: number;
    maxBytes?: number;
    stepBytes?: number;
}
interface GPUCapabilities {
    provider: string;
    hasWebGPU: boolean;
    hasWebNN: boolean;
    /**
     * NOT an amount of video memory. This is the largest single GPU storage
     * buffer allocated by the empirical probe, bounded by the adapter's
     * `maxBufferSize`. Browser baselines are commonly 256 MiB regardless of the
     * physical card, so treat this as a maximum-tensor-size budget, not as VRAM.
     */
    estimatedVRAM: number;
    /** Raw adapter limits, kept separate from the empirical probe. */
    adapterLimits: {
        maxBufferSize: number;
        maxStorageBufferBindingSize: number;
    } | null;
    /** Evidence for how `estimatedVRAM` was obtained. */
    vramProbe: VRAMProbeResult | null;
    recommendedQuantization: 'fp32' | 'fp16' | 'int8' | 'int4';
}
/** A provider that was tried and could not create the session, and why. */
interface ProviderFailure {
    provider: string;
    message: string;
}
/**
 * RuntimeManager handles execution provider detection and ONNX session creation.
 * Implements a smart fallback chain: WebGPU → WebNN → WASM
 * with automatic quantization level recommendation based on available GPU memory.
 */
declare class RuntimeManager {
    private static cachedCapabilities;
    /**
     * Detect GPU capabilities and recommend the best execution configuration.
     */
    static detectCapabilities(): Promise<GPUCapabilities>;
    /**
     * Get the best available execution provider with smart fallback.
     * Priority: WebGPU → WebNN → WASM
     */
    static getBestExecutionProvider(): Promise<string>;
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
    static createSession(modelBuffer: ArrayBuffer, providers?: string[]): Promise<{
        session: ort.InferenceSession;
        provider: string;
        failures: ProviderFailure[];
    }>;
    /**
     * Empirically probe the largest single storage buffer the adapter's device
     * will allocate. Allocates and destroys one buffer at a time; never relies on
     * `maxBufferSize` as if it were physical VRAM.
     */
    static probeVRAM(adapter: any, options?: VRAMProbeOptions): Promise<VRAMProbeResult>;
    /**
     * Resolve `promise`, or resolve to `null` if it has not settled within `ms`.
     * Used to stop a hung GPU driver from blocking model loading forever.
     */
    private static withTimeout;
    /**
     * Estimate if a model of given size (bytes) can fit in available VRAM.
     */
    static canFitModel(modelSizeBytes: number): Promise<boolean>;
    /**
     * Reset cached capabilities (useful for testing or re-detection).
     */
    static resetCache(): void;
}

interface TokenizerConfig {
    vocab: Record<string, number>;
    /** Keep the legacy uncased default; set false for cased WordPiece vocabularies. */
    lowercase?: boolean;
    /**
     * BPE merge rules, either `"a b"` (older HuggingFace tokenizer.json) or
     * `["a", "b"]` (newer tokenizer.json). Accepted and normalised. When present,
     * `encode()` applies these merges and preserves case by default; otherwise it
     * uses WordPiece.
     */
    merges?: Array<string | [string, string]>;
    specialTokens?: Record<string, number>;
    maxLength?: number;
    padTokenId?: number;
    unkTokenId?: number;
    clsTokenId?: number;
    sepTokenId?: number;
    /**
     * Optional marker prepended to the first BPE piece of each word, e.g. `"▁"`
     * for SentencePiece vocabularies or `"Ġ"` for byte-level BPE vocabularies.
     * Without it, pieces are looked up exactly as produced by the merge table.
     */
    bpeSpaceMarker?: string;
    /**
     * HuggingFace `BertNormalizer.clean_text`: drop control characters and
     * U+FFFD, and turn every whitespace character into a plain space.
     */
    cleanText?: boolean;
    /** HuggingFace `BertNormalizer.handle_chinese_chars`: put spaces around CJK ideographs. */
    handleChineseChars?: boolean;
    /** HuggingFace `BertNormalizer.strip_accents`: decompose (NFD) and drop combining marks. */
    stripAccents?: boolean;
}
interface EncodingResult {
    inputIds: Int32Array;
    attentionMask: Int32Array;
    tokenTypeIds?: Int32Array;
    /** int64 view for ONNX models declared as `tensor(int64)`. */
    inputIdsInt64: BigInt64Array;
    attentionMaskInt64: BigInt64Array;
    tokenTypeIdsInt64?: BigInt64Array;
}
/**
 * Production BPE/WordPiece tokenizer for ONNX model inference.
 * Supports loading vocabularies from JSON, encoding text to token IDs,
 * and decoding token IDs back to text.
 */
declare class Tokenizer {
    private lowercase;
    private vocab;
    private inverseVocab;
    private merges;
    private specialTokens;
    private maxLength;
    private padTokenId;
    private unkTokenId;
    private clsTokenId;
    private sepTokenId;
    private bpeCache;
    private mergeRanks;
    private usesBPE;
    private bpeSpaceMarker;
    private cleanText;
    private handleChineseChars;
    private stripAccents;
    constructor(config: TokenizerConfig);
    /**
     * Load tokenizer configuration from a JSON URL (tokenizer.json or vocab.json).
     */
    static fromUrl(url: string, options?: DownloadOptions): Promise<Tokenizer>;
    /**
     * Build a tokenizer from already-parsed JSON: a HuggingFace `tokenizer.json`
     * or a plain `{ token: id }` vocabulary.
     */
    static fromJSON(config: any): Tokenizer;
    private static normalizerConfig;
    /**
     * Encode text into token IDs with attention mask.
     * Handles WordPiece tokenization for BERT-like models.
     */
    encode(text: string, options?: {
        addSpecialTokens?: boolean;
        maxLength?: number;
        padding?: boolean;
    }): EncodingResult;
    /**
     * Decode token IDs back to text.
     */
    decode(tokens: Int32Array | number[]): string;
    /**
     * Get vocabulary size.
     */
    get vocabSize(): number;
    /**
     * Resolve a special token (e.g. `</s>`, `<|endoftext|>`) to its ID, whether it
     * was declared in `specialTokens` or is present in the main vocabulary.
     */
    getSpecialTokenId(token: string): number | undefined;
    /** Text clean-up in the order HuggingFace's BertNormalizer applies it. */
    private normalize;
    /**
     * Pre-tokenize text: normalize, split on whitespace and punctuation boundaries.
     */
    private preTokenize;
    /**
     * Tokenize a single word using the tokenizer's model type: BPE when a merge
     * table is present, WordPiece otherwise.
     */
    private tokenizeWord;
    /**
     * Apply the merge table to a word, then map the resulting pieces to IDs.
     * Unknown pieces fall back to the unknown token rather than throwing, which
     * matches ONNX Runtime's text-tokenizer behaviour.
     */
    private tokenizeWordBPE;
    /**
     * Apply BPE merges to a word (for BPE-style tokenizers like GPT-2/Llama).
     * Merge rules are applied in ascending rank order until no adjacent pair is
     * present in the merge table; caching is keyed on the original word.
     */
    private applyBPE;
    private static toInt64;
}

declare class ImageProcessor {
    static imageDataToFloat32Array(imageData: ImageData, options?: {
        normalize?: boolean;
        layout?: 'NCHW' | 'NHWC';
    }): Float32Array;
}

interface AudioFramingOptions {
    frameSize?: number;
    hopSize?: number;
    window?: 'hann' | 'hamming' | 'rectangular';
    preEmphasis?: number;
}
interface MelSpectrogramOptions extends AudioFramingOptions {
    sampleRate?: number;
    fftSize?: number;
    numMelBins?: number;
    minFreq?: number;
    maxFreq?: number;
    logMel?: boolean;
    epsilon?: number;
    layout?: 'NTC' | 'NCT';
}
interface AudioTensorOutput {
    data: Float32Array;
    shape: [number, number, number];
    numFrames: number;
    numBins: number;
}
declare class StreamingAudioBuffer {
    private buffer;
    readonly frameSize: number;
    readonly hopSize: number;
    constructor(frameSize?: number, hopSize?: number);
    get length(): number;
    reset(): void;
    push(chunk: Float32Array): Float32Array[];
    flush(): Float32Array | null;
}
declare class AudioProcessor {
    static hzToMel(hz: number): number;
    static melToHz(mel: number): number;
    static applyPreEmphasis(samples: Float32Array, alpha?: number): Float32Array;
    static getWindow(size: number, type?: 'hann' | 'hamming' | 'rectangular'): Float32Array;
    static frameAudio(samples: Float32Array, options?: AudioFramingOptions): Float32Array[];
    static computePowerSpectrum(frame: Float32Array, fftSize?: number): Float32Array;
    static createMelFilterbank(numMelBins?: number, sampleRate?: number, fftSize?: number, minFreq?: number, maxFreq?: number): Float32Array[];
    static extractMelSpectrogram(samples: Float32Array, options?: MelSpectrogramOptions): AudioTensorOutput;
}

interface EdgeInferOptions extends ModelOptions, DownloadOptions {
    tokenizerUrl?: string;
    tokenizerConfig?: TokenizerConfig;
    /**
     * Force int64 text input tensors. By default the engine reads the type each
     * input declares in the ONNX metadata, and uses int32 when there is none.
     */
    int64Inputs?: boolean;
}
interface GenerateOptions {
    /** Maximum number of new tokens to emit. Default: 64. */
    maxNewTokens?: number;
    /** 0 (default) is greedy decoding; >0 enables temperature sampling. */
    temperature?: number;
    /** Optional top-k truncation for sampling. 0 disables it. */
    topK?: number;
    /** Stop token. Defaults to the tokenizer's `</s>` when present. */
    eosTokenId?: number;
    /** Abort an in-flight stream between decode steps. */
    signal?: AbortSignal;
}
interface GenerationResult {
    text: string;
    tokenIds: number[];
}
interface GenerationEvent {
    tokenId: number;
    /** Best-effort decoded delta for this token. */
    text: string;
    index: number;
}
interface ChatMessage {
    role: 'system' | 'user' | 'assistant';
    content: string;
}
interface ChatOptions extends GenerateOptions {
    /** Override the default role-marker template for the target model. */
    chatTemplate?: (messages: ChatMessage[]) => string;
}
interface ChatResult extends GenerationResult {
    prompt: string;
}
/**
 * EdgeInfer — On-Device WebGPU/WASM AI Inference Engine.
 *
 * Executes ONNX models directly inside the browser using WebGPU (preferred)
 * or WebAssembly SIMD (fallback), with zero server API costs.
 *
 * Powered by: BitNet b1.58, Mamba-2 SSM, Matryoshka MRL research.
 */
declare class EdgeInfer {
    private session;
    private tokenizer;
    private _inputNames;
    private _outputNames;
    private _modelSize;
    private _provider;
    private _providerFailures;
    private _int64Inputs;
    private constructor();
    /**
     * Load a model from URL with automatic caching and optimal provider selection.
     */
    static load(modelUrl: string, options?: EdgeInferOptions): Promise<EdgeInfer>;
    /**
     * Create an EdgeInfer instance from a pre-loaded model buffer.
     */
    static fromBuffer(buffer: ArrayBuffer, options?: EdgeInferOptions): Promise<EdgeInfer>;
    /**
     * Set or replace the tokenizer after model load.
     */
    setTokenizer(tokenizer: Tokenizer): void;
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
    predict(inputs: Record<string, Float32Array | Int32Array | BigInt64Array>, shapes?: Record<string, readonly number[]>): Promise<Record<string, Float32Array>>;
    /**
     * Classify text using the loaded model.
     * Requires a tokenizer to be configured.
     */
    classify(text: string): Promise<ClassificationResult[]>;
    /**
     * Generate text embeddings for semantic search / RAG.
     * Returns a Float32Array of embedding dimensions.
     */
    embed(text: string): Promise<Float32Array>;
    /**
     * Generate Matryoshka-truncated embeddings at specified dimension.
     * Supports variable-dimension MRL embeddings (64d → 256d → 768d).
     */
    embedMatryoshka(text: string, dimension: number): Promise<Float32Array>;
    /**
     * Greedy or temperature-sampled autoregressive generation.
     *
     * Decoder models that expose `present.*` outputs and `past_key_values.*`
     * inputs reuse those tensors across steps (KV-cache). Models without cache
     * inputs are re-run over the full sequence each step.
     */
    generate(prompt: string, options?: GenerateOptions): Promise<GenerationResult>;
    /**
     * Stream generated tokens. The decoder loop is identical to generate(), but
     * each token is yielded as soon as it is chosen so a UI can paint before the
     * full completion finishes.
     */
    generateStream(prompt: string, options?: GenerateOptions): AsyncGenerator<GenerationEvent, void, unknown>;
    /**
     * Stream a chat completion using a role-marker template. The default template
     * is model-agnostic; pass `chatTemplate` to match the target tokenizer.
     */
    chatStream(messages: ChatMessage[], options?: ChatOptions): AsyncGenerator<GenerationEvent, void, unknown>;
    /** Collect a chat completion. */
    chat(messages: ChatMessage[], options?: ChatOptions): Promise<ChatResult>;
    /** Pick the last-token logits from the first output that looks like logits. */
    private findLogits;
    /** Argmax (temperature 0) or temperature/top-k sampling over last-token logits. */
    private pickNextToken;
    private static pastInputName;
    /** Whether the model declares the named input as `tensor(int64)`. */
    private isInt64Input;
    /** Build the text input tensors in the dtype the model declares for each. */
    private textInputs;
    /**
     * Sentiment analysis.
     */
    sentiment(text: string): Promise<{
        label: string;
        score: number;
    }>;
    /**
     * Classify an image using a vision model.
     */
    classifyImage(imageData: ImageData, layout?: 'NCHW' | 'NHWC'): Promise<ClassificationResult[]>;
    /**
     * Detect objects in an image.
     */
    detectObjects(imageData: ImageData): Promise<Detection[]>;
    /**
     * Check GPU capabilities and recommended configuration.
     */
    static getCapabilities(): Promise<GPUCapabilities>;
    /**
     * Check if WebGPU is available for accelerated inference.
     */
    static isWebGPUAvailable(): Promise<boolean>;
    get inputNames(): readonly string[];
    get outputNames(): readonly string[];
    get modelSize(): number;
    /** The provider that created the running session, not the one that was hoped for. */
    get executionProvider(): string;
    /** Providers that were tried first and failed, with ONNX Runtime's reason. */
    get providerFailures(): readonly ProviderFailure[];
    /**
     * Release all resources (ONNX session, GPU memory).
     */
    dispose(): void;
    /** Run without discarding the output tensor dimensions needed by embed(). */
    private runInference;
    /** ONNX tensor shape for a 3-channel image tensor in the given layout. */
    private static imageShape;
    private requireTokenizer;
    private softmax;
    private poolEmbedding;
    private l2Normalize;
}

interface VectorRecord {
    id: string;
    text?: string;
    embedding: Float32Array;
    metadata?: Record<string, unknown>;
}
interface SearchResult {
    id: string;
    text?: string;
    metadata?: Record<string, unknown>;
    score: number;
    coarseScore: number;
}
interface VectorStore {
    add(records: VectorRecord[]): Promise<void>;
    getAll(): Promise<VectorRecord[]>;
    clear(): Promise<void>;
    count(): Promise<number>;
    close?(): void;
}
interface MatryoshkaOptions {
    dimensions?: number;
    coarseDimension?: number;
    refineTopK?: number;
    store?: VectorStore;
}
interface SearchOptions {
    topK?: number;
    refineTopK?: number;
    coarseDimension?: number;
    refine?: boolean;
}
declare function l2Normalize(vector: Float32Array, dimension?: number): Float32Array;
declare function truncateAndNormalize(vector: Float32Array, dimension: number): Float32Array;
declare function quantizeInt8(vector: Float32Array, dimension?: number): {
    data: Int8Array;
    scale: number;
};
declare function dequantizeInt8(data: Int8Array, scale: number): Float32Array;
declare class MemoryVectorStore implements VectorStore {
    private records;
    add(records: VectorRecord[]): Promise<void>;
    getAll(): Promise<VectorRecord[]>;
    clear(): Promise<void>;
    count(): Promise<number>;
}
declare class IndexedDbVectorStore implements VectorStore {
    private readonly dbName;
    private readonly storeName;
    private dbPromise;
    constructor(dbName?: string, storeName?: string);
    private open;
    add(records: VectorRecord[]): Promise<void>;
    getAll(): Promise<VectorRecord[]>;
    clear(): Promise<void>;
    count(): Promise<number>;
    close(): void;
}
declare class MatryoshkaIndex {
    readonly dimensions: number;
    readonly coarseDimension: number;
    readonly refineTopK: number;
    private store?;
    private ids;
    private texts;
    private metadata;
    private full;
    private coarse;
    private scales;
    private size;
    constructor(options?: MatryoshkaOptions);
    get count(): number;
    build(records: VectorRecord[], { persist }?: {
        persist?: boolean | undefined;
    }): Promise<void>;
    static load(store: VectorStore, options?: MatryoshkaOptions): Promise<MatryoshkaIndex>;
    search(query: Float32Array, options?: SearchOptions): SearchResult[];
    exactSearchAtDimension(query: Float32Array, dimension: number, topK?: number): Array<{
        index: number;
        score: number;
    }>;
    recallAtK(queries: Float32Array[], groundTruth: string[][], dimension: number, topK?: number): number;
    get idList(): readonly string[];
}
type EmbedFn = (text: string) => Promise<Float32Array> | Float32Array;
declare function embedMatryoshka(text: string, dimension: number, embed: EmbedFn): Promise<Float32Array>;
declare function createMatryoshkaEmbedder(embed: EmbedFn): (text: string, dimension?: number) => Promise<Float32Array<ArrayBufferLike>>;

interface ModelState {
    tokens: number[];
    /** Opaque KV-cache handle for cache-aware adapters. */
    cache?: unknown;
}
interface DecodeResult {
    state: ModelState;
    /**
     * One next-token distribution for each input position, plus one distribution
     * after the last input token. Length = tokens.length + 1. Calling decode()
     * with an empty token array returns the distribution after the current state.
     */
    logits: Float32Array[];
}
interface LanguageModel {
    readonly vocabSize: number;
    prefill(tokens: number[]): Promise<ModelState>;
    decode(state: ModelState, tokens: number[]): Promise<DecodeResult>;
    /**
     * Drop cache entries after `length` total tokens. Cache-aware adapters must
     * implement this; stateless models can just slice the token list.
     */
    truncate(state: ModelState, length: number): ModelState;
}
interface SpeculativeOptions {
    draft: LanguageModel;
    target: LanguageModel;
    gamma?: number;
    rng?: () => number;
    eosTokenId?: number;
}
interface SpeculativeStats {
    outputTokens: number;
    draftTokens: number;
    acceptedTokens: number;
    bonusTokens: number;
    rejectedTokens: number;
    targetCalls: number;
    draftCalls: number;
    acceptanceRate: number;
    targetCallsPerToken: number;
    elapsedMs: number;
    tokensPerSecond: number;
}
interface SpeculativeGenerationResult {
    tokens: number[];
    stats: SpeculativeStats;
}
declare class SpeculativeDecoder {
    readonly draft: LanguageModel;
    readonly target: LanguageModel;
    readonly gamma: number;
    private readonly rng;
    private readonly eosTokenId?;
    constructor(options: SpeculativeOptions);
    generate(prompt: number[], maxNewTokens?: number, { temperature }?: {
        temperature?: number;
    }): Promise<SpeculativeGenerationResult>;
    private draftBatch;
}
declare function softmax(logits: Float32Array, temperature?: number): Float32Array;
declare function probability(logits: Float32Array, token: number, temperature?: number): number;
declare function sample(distribution: Float32Array, random: number): number;
declare function residualDistribution(targetLogits: Float32Array, draftProbabilities: Float32Array, temperature?: number): Float32Array;
type LogitPolicy = (tokens: number[]) => Float32Array;
/** Deterministic mock used by tests and the throughput benchmark. */
declare class MockLanguageModel implements LanguageModel {
    private readonly policy;
    readonly vocabSize: number;
    private readonly latencyMs;
    constructor(policy: LogitPolicy, vocabSize: number, latencyMs?: number);
    prefill(tokens: number[]): Promise<ModelState>;
    decode(state: ModelState, tokens: number[]): Promise<DecodeResult>;
    truncate(state: ModelState, length: number): ModelState;
}

interface OnnxCausalOptions {
    inputIdsName?: string;
    attentionMaskName?: string;
    positionIdsName?: string;
    logitsName?: string;
}
declare class OnnxCausalLM implements LanguageModel {
    private readonly session;
    readonly vocabSize: number;
    private readonly inputIdsName;
    private readonly attentionMaskName;
    private readonly positionIdsName?;
    private readonly logitsName;
    constructor(session: ort.InferenceSession, vocabSize: number, options?: OnnxCausalOptions);
    prefill(tokens: number[]): Promise<ModelState>;
    decode(state: ModelState, tokens: number[]): Promise<DecodeResult>;
    truncate(state: ModelState, length: number): ModelState;
}

type AgentWorkflowErrorCode = 'EMPTY_STEPS' | 'MALFORMED_STEP' | 'STEP_TIMEOUT' | 'TOOL_EXECUTION_FAILED' | 'MAX_RETRIES_EXCEEDED' | 'LEVERAGE_EVALUATION_FAILED';
declare class AgentWorkflowError extends Error {
    readonly code: AgentWorkflowErrorCode;
    readonly stepId?: string;
    readonly cause?: unknown;
    constructor(code: AgentWorkflowErrorCode, message: string, stepId?: string, options?: {
        cause?: unknown;
    });
}
interface WorkflowStepResult<TContext> {
    stepId: string;
    name: string;
    durationMs: number;
    retries: number;
    success: boolean;
    delta?: Partial<TContext>;
}
interface WorkflowStepConfig<TContext> {
    id: string;
    name?: string;
    run: (context: Readonly<TContext>) => Promise<Partial<TContext> | void>;
    maxRetries?: number;
    timeoutMs?: number;
    condition?: (context: Readonly<TContext>) => boolean;
}
interface LeverageScoreReport {
    score: number;
    highLeverage: boolean;
    rationale: string;
}
interface AgentWorkflowOptions<TContext> {
    name: string;
    steps: WorkflowStepConfig<TContext>[];
    initialContext: TContext;
    leverageEvaluator?: (context: Readonly<TContext>, stepHistory: WorkflowStepResult<TContext>[]) => LeverageScoreReport;
}
interface AgentWorkflowExecutionReport<TContext> {
    workflowName: string;
    success: boolean;
    finalContext: TContext;
    totalDurationMs: number;
    steps: WorkflowStepResult<TContext>[];
    leverage?: LeverageScoreReport;
}
declare class AgentWorkflowEngine<TContext extends Record<string, unknown>> {
    execute(options: AgentWorkflowOptions<TContext>): Promise<AgentWorkflowExecutionReport<TContext>>;
    private runWithTimeout;
}
declare function runAgentWorkflow<TContext extends Record<string, unknown>>(options: AgentWorkflowOptions<TContext>): Promise<AgentWorkflowExecutionReport<TContext>>;

type TradeDocumentType = 'commercial_invoice' | 'bill_of_lading' | 'customs_declaration' | 'packing_list';
interface TradeLineItem {
    readonly description: string;
    readonly hsCode: string;
    readonly quantity: number;
    readonly unitPrice: number;
    readonly totalAmount: number;
    readonly weightKg?: number;
}
interface TradeDocument {
    readonly id: string;
    readonly documentType: TradeDocumentType;
    readonly originCountry: string;
    readonly destinationCountry: string;
    readonly currency: string;
    readonly totalValue: number;
    readonly lineItems: readonly TradeLineItem[];
    readonly exporter: string;
    readonly importer: string;
    readonly declaredWeightKg?: number;
}
type LogisticsComplianceErrorCode = 'EMPTY_DOCUMENT' | 'INVALID_LINE_ITEMS' | 'MALFORMED_HS_CODE' | 'CORRIDOR_SANCTION_VIOLATION' | 'RECONCILIATION_MISMATCH' | 'PROCESSING_TIMEOUT';
declare class LogisticsComplianceError extends Error {
    readonly code: LogisticsComplianceErrorCode;
    readonly documentId?: string;
    readonly field?: string;
    constructor(code: LogisticsComplianceErrorCode, message: string, documentId?: string, field?: string);
}
interface ValidationException {
    readonly code: string;
    readonly severity: 'info' | 'warning' | 'critical' | 'human_review_required';
    readonly message: string;
    readonly field?: string;
}
interface ComplianceAuditReport {
    readonly documentId: string;
    readonly documentType: TradeDocumentType;
    readonly compliant: boolean;
    readonly riskScore: number;
    readonly exceptions: readonly ValidationException[];
    readonly requiresHumanInTheLoop: boolean;
    readonly auditChecksum: string;
    readonly processedAt: string;
}
interface ReconciliationReport {
    readonly reconciled: boolean;
    readonly invoiceId: string;
    readonly billOfLadingId: string;
    readonly valueVariance: number;
    readonly weightVarianceKg: number;
    readonly exceptions: readonly ValidationException[];
    readonly auditChecksum: string;
}
interface ComplianceRule {
    readonly ruleId: string;
    readonly sanctionedCorridors?: readonly string[];
    readonly prohibitedHsPrefixes?: readonly string[];
    readonly maxHighRiskThreshold?: number;
    readonly tolerancePercent?: number;
}
declare class LogisticsCompliancePipeline {
    private readonly rules;
    constructor(rules?: readonly ComplianceRule[]);
    validateTradeDocument(doc: TradeDocument, options?: {
        timeoutMs?: number;
        signal?: AbortSignal;
    }): Promise<ComplianceAuditReport>;
    reconcileInvoiceWithBillOfLading(invoice: TradeDocument, bol: TradeDocument, options?: {
        tolerancePercent?: number;
    }): Promise<ReconciliationReport>;
}
declare function validateTradeDocument(doc: TradeDocument, options?: {
    timeoutMs?: number;
    signal?: AbortSignal;
}): Promise<ComplianceAuditReport>;

type DealGateErrorCode = 'EMPTY_INPUT' | 'MALFORMED_INPUT' | 'DEPENDENCY_FAILED';
declare class DealGateError extends Error {
    readonly code: DealGateErrorCode;
    constructor(code: DealGateErrorCode, message: string);
}
interface TransactionLineItem {
    metric: string;
    predictedValue: number;
    confirmedRange: [number, number];
    sourceRef: string;
    documentId: string;
}
interface UnderwritingRequest {
    dealId: string;
    clientTenantId: string;
    workflowTemplateId: string;
    items: TransactionLineItem[];
    securityReviewed: boolean;
    confidenceThreshold?: number;
}
interface UnderwritingReport {
    dealId: string;
    clientTenantId: string;
    hitRate: number;
    verifiedCount: number;
    flaggedMetrics: string[];
    provenanceRefs: string[];
    approved: boolean;
    deterministicChecksum: string;
    summary: string;
}
type DealSourceResolver = (documentId: string, sourceRef: string) => Promise<boolean>;
declare function evaluateClientDealDeployment(request: UnderwritingRequest, sourceResolver: DealSourceResolver): Promise<UnderwritingReport>;

type InferenceKind = 'classify' | 'detect' | 'generate';
interface RubricCheckSpec {
    id: 'valid_envelope' | 'normalized_scores' | 'clean_labels_and_text' | 'valid_bbox_geometry' | 'finite_latency_metadata';
    weight: number;
    threshold: number;
    description: string;
}
interface InferenceRubric {
    version: number;
    passThreshold: number;
    maxRounds: number;
    checks: RubricCheckSpec[];
}
interface InferenceRecord {
    id?: string;
    kind: InferenceKind | string;
    model: string;
    provider?: string;
    latencyMs?: number | string;
    imageWidth?: number;
    imageHeight?: number;
    output: unknown;
}
interface VerificationIssue {
    checkId: RubricCheckSpec['id'];
    code: string;
    field: string;
    message: string;
    mechanical: boolean;
}
interface CheckScore {
    id: RubricCheckSpec['id'];
    weight: number;
    threshold: number;
    earned: number;
    passed: boolean;
}
interface VerifyResult {
    recordId: string;
    score: number;
    passThreshold: number;
    passed: boolean;
    checkResults: CheckScore[];
    issues: VerificationIssue[];
}
interface RepairLedgerEntry {
    recordId: string;
    round: number;
    scoreBefore: number;
    scoreAfter: number;
    passed: boolean;
    fixesApplied: string[];
    humanReport: string[];
}
interface RepairResult {
    record: InferenceRecord;
    initialResult: VerifyResult;
    finalResult: VerifyResult;
    passed: boolean;
    rounds: number;
    ledger: RepairLedgerEntry[];
    ledgerLines: string[];
    humanReport: string[];
    requiresHumanReview: boolean;
}
interface BatchEvalSummary {
    total: number;
    passedBefore: number;
    passedAfter: number;
    meanScoreBefore: number;
    meanScoreAfter: number;
    humanReviewCount: number;
    results: RepairResult[];
    ledgerLines: string[];
}
declare const DEFAULT_INFERENCE_RUBRIC: InferenceRubric;
declare function verifyInferenceOutput(record: InferenceRecord, rubric?: InferenceRubric): VerifyResult;
declare function repairInferenceOutput(record: InferenceRecord, rubric?: InferenceRubric, maxRounds?: number): RepairResult;
declare function runVerifyRepairBatch(records: InferenceRecord[], rubric?: InferenceRubric): BatchEvalSummary;

type CiRunnerPlanErrorCode = 'EMPTY_INPUT' | 'MALFORMED_INPUT' | 'CYCLE_DETECTED' | 'PROBE_FAILED';
/** Typed error with remediation context for CI pipeline planning. */
declare class CiRunnerPlanError extends Error {
    readonly code: CiRunnerPlanErrorCode;
    constructor(code: CiRunnerPlanErrorCode, message: string);
}
interface CiJobSpec {
    id: string;
    dependsOn: string[];
    estimatedDurationSec: number;
    cpuCores: number;
    memoryGiB: number;
    runnerPool: string;
    usesGpu?: boolean;
    needsSecrets?: boolean;
    cacheKey?: string;
}
interface RunnerPoolSpec {
    name: string;
    maxReplicas: number;
    cpuPerRunner: number;
    memoryGiBPerRunner: number;
    ephemeral: boolean;
    hasGpu?: boolean;
}
interface CiPipelineSpec {
    pipelineId: string;
    isForkPullRequest?: boolean;
    jobs: CiJobSpec[];
    runnerPools: RunnerPoolSpec[];
    policy: {
        maxJobDurationSec: number;
        requireEphemeralForSecrets: boolean;
        disallowSecretForkExposure: boolean;
    };
}
interface RunnerCapacityProbeResult {
    availableReplicas: number;
}
type RunnerCapacityProbe = (poolName: string) => Promise<RunnerCapacityProbeResult>;
interface CiFinding {
    code: 'SECRET_FORK_EXPOSURE' | 'NON_EPHEMERAL_SECRET_RUNNER' | 'CAPACITY_MISMATCH' | 'DURATION_LIMIT_EXCEEDED' | 'POOL_OVER_CAPACITY';
    jobId: string;
    message: string;
}
interface CiWave {
    index: number;
    jobIds: string[];
    durationSec: number;
}
interface CiPipelinePlan {
    pipelineId: string;
    approved: boolean;
    waves: CiWave[];
    serialDurationSec: number;
    criticalPathSec: number;
    speedup: number;
    peakRunnersByPool: Record<string, number>;
    findings: CiFinding[];
    deterministicChecksum: string;
}
/** Validate CI DAGs, enforce runner security/capacity policies, and plan parallel waves. */
declare function planCiPipeline(spec: CiPipelineSpec, probeRunner?: RunnerCapacityProbe): Promise<CiPipelinePlan>;

declare const PAGED_ATTENTION_BLOCK_SIZE = 16;
declare const PAGED_ATTENTION_MAX_HEAD_DIM = 128;
declare const PAGED_ATTENTION_WORKGROUP_SIZE = 64;
type PagedAttentionErrorCode = 'INVALID_PARAMS' | 'WEBGPU_UNAVAILABLE' | 'NON_FINITE_SCORE';
declare class PagedAttentionError extends Error {
    readonly code: PagedAttentionErrorCode;
    constructor(code: PagedAttentionErrorCode, message: string);
}
interface PagedAttentionParams {
    device: GPUDevice;
    /** Single layer slice; the cache layout is [block][slot][kv_head][head_dim]. */
    layer: number;
    pastLen: number;
    numQueryHeads: number;
    numKvHeads: number;
    headDim: number;
    maxSeqLen: number;
    /** Must be 16. Present for forward compatibility and explicitness. */
    blockSize?: number;
    /** Defaults to 1 / sqrt(headDim). */
    scale?: number;
    /** Flat [numQueryHeads * headDim], row-major. */
    query: Float32Array;
    /** Flat [numBlocks * blockSize * numKvHeads * headDim] for ONE layer. */
    keyCache: Float32Array;
    /** Same shape as keyCache. */
    valueCache: Float32Array;
    /** Logical -> physical block ids, a permutation of [0, numBlocks). */
    blockTable: Uint32Array;
}
interface PagedAttentionResult {
    /** Flat [numQueryHeads * headDim], row-major. */
    output: Float32Array;
}
declare function runPagedAttention(params: PagedAttentionParams): Promise<PagedAttentionResult>;

/** WGSL source for the paged-attention decode kernel (float32, single layer). */
declare const PAGED_ATTENTION_WGSL: string;

interface GpuKernelConfig {
    name: string;
    wgsl: string;
    workgroupSize: [number, number, number];
    elementsCount: number;
    bytesPerElement?: number;
}
interface GpuBenchmarkResult {
    kernelName: string;
    durationMs: number;
    elementsProcessed: number;
    gflops: number;
    bandwidthGBs: number;
    timestampSupported: boolean;
}
declare const TENSOR_REDUCTION_WGSL = "\n@group(0) @binding(0) var<storage, read> input_data: array<f32>;\n@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;\n\nvar<workgroup> sdata: array<f32, 64>;\n\n@compute @workgroup_size(64, 1, 1)\nfn main(\n  @builtin(global_invocation_id) global_id: vec3<u32>,\n  @builtin(local_invocation_id) local_id: vec3<u32>,\n  @builtin(workgroup_id) group_id: vec3<u32>\n) {\n  let tid = local_id.x;\n  let idx = global_id.x;\n  sdata[tid] = input_data[idx];\n  workgroupBarrier();\n\n  var s: u32 = 32u;\n  while (s > 0u) {\n    if (tid < s) {\n      sdata[tid] = sdata[tid] + sdata[tid + s];\n    }\n    workgroupBarrier();\n    s = s >> 1u;\n  }\n\n  if (tid == 0u) {\n    output_data[group_id.x] = sdata[0];\n  }\n}\n";
declare function calculateKernelThroughput(elements: number, durationMs: number, bytesPerElement?: number, flopsPerElement?: number): {
    gflops: number;
    bandwidthGBs: number;
};
declare function cpuReferenceReduction(data: Float32Array): number;

export { AgentWorkflowEngine, AgentWorkflowError, type AgentWorkflowErrorCode, type AgentWorkflowExecutionReport, type AgentWorkflowOptions, type AudioFramingOptions, AudioProcessor, type AudioTensorOutput, type BatchEvalSummary, type ChatMessage, type ChatOptions, type ChatResult, type CheckScore, type CiFinding, type CiJobSpec, type CiPipelinePlan, type CiPipelineSpec, CiRunnerPlanError, type CiRunnerPlanErrorCode, type CiWave, type ClassificationResult, type ComplianceAuditReport, type ComplianceRule, DEFAULT_INFERENCE_RUBRIC, DealGateError, type DealGateErrorCode, type DealSourceResolver, type DecodeResult, type Detection, type DownloadOptions, type DownloadProgress, EdgeInfer, type EdgeInferOptions, type EmbedFn, type EncodingResult, EventEmitter, type GPUCapabilities, type GenerateOptions, type GenerationEvent, type GenerationResult, type GpuBenchmarkResult, type GpuKernelConfig, ImageProcessor, IndexedDbVectorStore, type InferenceKind, type InferenceRecord, type InferenceRubric, type LanguageModel, type LeverageScoreReport, LogisticsComplianceError, type LogisticsComplianceErrorCode, LogisticsCompliancePipeline, type LogitPolicy, MatryoshkaIndex, type MatryoshkaOptions, type MelSpectrogramOptions, MemoryVectorStore, MockLanguageModel, ModelCache, type ModelOptions, type ModelState, OnnxCausalLM, type OnnxCausalOptions, PAGED_ATTENTION_BLOCK_SIZE, PAGED_ATTENTION_MAX_HEAD_DIM, PAGED_ATTENTION_WGSL, PAGED_ATTENTION_WORKGROUP_SIZE, PagedAttentionError, type PagedAttentionErrorCode, type PagedAttentionParams, type PagedAttentionResult, type ProviderFailure, type ReconciliationReport, type RepairLedgerEntry, type RepairResult, type RubricCheckSpec, type RunnerCapacityProbe, type RunnerCapacityProbeResult, type RunnerPoolSpec, RuntimeManager, type SearchOptions, type SearchResult, SpeculativeDecoder, type SpeculativeGenerationResult, type SpeculativeOptions, type SpeculativeStats, StreamingAudioBuffer, TENSOR_REDUCTION_WGSL, Tokenizer, type TokenizerConfig, type TradeDocument, type TradeDocumentType, type TradeLineItem, type TransactionLineItem, type UnderwritingReport, type UnderwritingRequest, type VRAMProbeOptions, type VRAMProbeResult, type ValidationException, type VectorRecord, type VectorStore, type VerificationIssue, type VerifyResult, type WorkflowStepConfig, type WorkflowStepResult, calculateKernelThroughput, cpuReferenceReduction, createMatryoshkaEmbedder, dequantizeInt8, embedMatryoshka, evaluateClientDealDeployment, l2Normalize, planCiPipeline, probability, quantizeInt8, repairInferenceOutput, residualDistribution, runAgentWorkflow, runPagedAttention, runVerifyRepairBatch, sample, softmax, truncateAndNormalize, validateTradeDocument, verifyInferenceOutput };
