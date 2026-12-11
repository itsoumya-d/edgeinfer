// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

export type InferenceKind = 'classify' | 'detect' | 'generate';

export interface RubricCheckSpec {
  id:
    | 'valid_envelope'
    | 'normalized_scores'
    | 'clean_labels_and_text'
    | 'valid_bbox_geometry'
    | 'finite_latency_metadata';
  weight: number;
  threshold: number;
  description: string;
}

export interface InferenceRubric {
  version: number;
  passThreshold: number;
  maxRounds: number;
  checks: RubricCheckSpec[];
}

export interface InferenceRecord {
  id?: string;
  kind: InferenceKind | string;
  model: string;
  provider?: string;
  latencyMs?: number | string;
  imageWidth?: number;
  imageHeight?: number;
  output: unknown;
}

export interface VerificationIssue {
  checkId: RubricCheckSpec['id'];
  code: string;
  field: string;
  message: string;
  mechanical: boolean;
}

export interface CheckScore {
  id: RubricCheckSpec['id'];
  weight: number;
  threshold: number;
  earned: number;
  passed: boolean;
}

export interface VerifyResult {
  recordId: string;
  score: number;
  passThreshold: number;
  passed: boolean;
  checkResults: CheckScore[];
  issues: VerificationIssue[];
}

export interface RepairLedgerEntry {
  recordId: string;
  round: number;
  scoreBefore: number;
  scoreAfter: number;
  passed: boolean;
  fixesApplied: string[];
  humanReport: string[];
}

export interface RepairResult {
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

export interface BatchEvalSummary {
  total: number;
  passedBefore: number;
  passedAfter: number;
  meanScoreBefore: number;
  meanScoreAfter: number;
  humanReviewCount: number;
  results: RepairResult[];
  ledgerLines: string[];
}

export const DEFAULT_INFERENCE_RUBRIC: InferenceRubric = {
  version: 1,
  passThreshold: 80,
  maxRounds: 3,
  checks: [
    {
      id: 'valid_envelope',
      weight: 20,
      threshold: 20,
      description: 'Record kind is classify|detect|generate, model is non-empty, and provider is normalized (webgpu|wasm|cpu).',
    },
    {
      id: 'normalized_scores',
      weight: 25,
      threshold: 25,
      description: 'Classification/detection scores are finite in [0,1], descending (and classify sums near 1); generate tokenIds are non-negative integers.',
    },
    {
      id: 'clean_labels_and_text',
      weight: 20,
      threshold: 20,
      description: 'Labels and generated text are non-empty strings free of leading/trailing whitespace or control characters.',
    },
    {
      id: 'valid_bbox_geometry',
      weight: 20,
      threshold: 20,
      description: 'Detection bboxes [x1,y1,x2,y2] are finite, non-degenerate (x1 < x2, y1 < y2), and within image bounds.',
    },
    {
      id: 'finite_latency_metadata',
      weight: 15,
      threshold: 15,
      description: 'Inference latencyMs is a finite non-negative number.',
    },
  ],
};

const VALID_KINDS = new Set(['classify', 'detect', 'generate']);
const VALID_PROVIDERS = new Set(['webgpu', 'wasm', 'cpu']);
const CONTROL_CHAR_RE = /[\u0000-\u001F\u007F]/g;

function cleanText(raw: string): string {
  return raw.replace(CONTROL_CHAR_RE, '').trim();
}

function isDirtyText(raw: string): boolean {
  return raw !== cleanText(raw);
}

function parseFiniteNum(val: unknown): number | null {
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function deepClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function getBounds(record: InferenceRecord): { w: number; h: number } {
  const w = typeof record.imageWidth === 'number' && Number.isFinite(record.imageWidth) && record.imageWidth > 0 ? record.imageWidth : 1;
  const h = typeof record.imageHeight === 'number' && Number.isFinite(record.imageHeight) && record.imageHeight > 0 ? record.imageHeight : 1;
  return { w, h };
}

function evaluateEnvelope(record: InferenceRecord, issues: VerificationIssue[]): boolean {
  let ok = true;
  if (typeof record.kind !== 'string' || !VALID_KINDS.has(record.kind)) {
    ok = false;
    issues.push({ checkId: 'valid_envelope', code: 'UNKNOWN_KIND', field: 'kind', message: `Unsupported inference kind: ${String(record.kind)}`, mechanical: false });
  }
  if (typeof record.model !== 'string' || cleanText(record.model) === '') {
    ok = false;
    issues.push({ checkId: 'valid_envelope', code: 'EMPTY_MODEL', field: 'model', message: 'Model identifier is empty and cannot be guessed.', mechanical: false });
  } else if (isDirtyText(record.model)) {
    ok = false;
    issues.push({ checkId: 'valid_envelope', code: 'MODEL_WHITESPACE', field: 'model', message: 'Model identifier contains surrounding whitespace or control characters.', mechanical: true });
  }
  if (record.provider === undefined || record.provider === null || String(record.provider).trim() === '') {
    ok = false;
    issues.push({ checkId: 'valid_envelope', code: 'MISSING_PROVIDER', field: 'provider', message: 'Provider omitted; default to wasm.', mechanical: true });
  } else {
    const rawProv = String(record.provider);
    const normProv = cleanText(rawProv).toLowerCase();
    if (!VALID_PROVIDERS.has(normProv)) {
      ok = false;
      issues.push({ checkId: 'valid_envelope', code: 'UNKNOWN_PROVIDER', field: 'provider', message: `Unknown provider "${rawProv}".`, mechanical: false });
    } else if (rawProv !== normProv) {
      ok = false;
      issues.push({ checkId: 'valid_envelope', code: 'PROVIDER_CASE_OR_WS', field: 'provider', message: `Provider "${rawProv}" needs normalization to "${normProv}".`, mechanical: true });
    }
  }
  return ok;
}

function evaluateScores(record: InferenceRecord, issues: VerificationIssue[]): boolean {
  if (record.kind === 'generate') {
    const out = record.output as { text?: unknown; tokenIds?: unknown } | null;
    if (!out || typeof out !== 'object' || Array.isArray(out)) {
      issues.push({ checkId: 'normalized_scores', code: 'INVALID_GENERATE_OUTPUT', field: 'output', message: 'Generation output must be an object with text and tokenIds.', mechanical: false });
      return false;
    }
    if (!Array.isArray(out.tokenIds) || out.tokenIds.length === 0) {
      issues.push({ checkId: 'normalized_scores', code: 'MISSING_TOKEN_IDS', field: 'output.tokenIds', message: 'tokenIds array is missing or empty and cannot be invented.', mechanical: false });
      return false;
    }
    let ok = true;
    out.tokenIds.forEach((tok, idx) => {
      const n = parseFiniteNum(tok);
      if (n === null || !Number.isInteger(n) || n < 0) {
        ok = false;
        issues.push({ checkId: 'normalized_scores', code: 'INVALID_TOKEN_ID', field: `output.tokenIds[${idx}]`, message: `Token ID "${String(tok)}" is not a non-negative integer.`, mechanical: false });
      } else if (typeof tok === 'string') {
        ok = false;
        issues.push({ checkId: 'normalized_scores', code: 'STRING_TOKEN_ID', field: `output.tokenIds[${idx}]`, message: `Token ID "${tok}" is a string and should be coerced to integer.`, mechanical: true });
      }
    });
    return ok;
  }

  if (!Array.isArray(record.output) || (record.kind === 'classify' && record.output.length === 0)) {
    issues.push({ checkId: 'normalized_scores', code: 'EMPTY_OR_INVALID_OUTPUT', field: 'output', message: 'Output array is empty or malformed.', mechanical: false });
    return false;
  }

  let ok = true;
  const numericScores: number[] = [];
  record.output.forEach((item, idx) => {
    const row = item as { score?: unknown };
    const raw = row?.score;
    const num = parseFiniteNum(raw);
    if (num === null || num < -0.05 || num > 1.05) {
      ok = false;
      issues.push({ checkId: 'normalized_scores', code: 'CORRUPT_SCORE', field: `output[${idx}].score`, message: `Score "${String(raw)}" is corrupted outside [-0.05, 1.05].`, mechanical: false });
      return;
    }
    numericScores.push(num);
    if (typeof raw === 'string') {
      ok = false;
      issues.push({ checkId: 'normalized_scores', code: 'STRING_SCORE', field: `output[${idx}].score`, message: `Score "${raw}" should be coerced to number.`, mechanical: true });
    }
    if (num < 0 || num > 1) {
      ok = false;
      issues.push({ checkId: 'normalized_scores', code: 'SCORE_CLAMP_DRIFT', field: `output[${idx}].score`, message: `Score ${num} has minor drift outside [0,1] and can be clamped.`, mechanical: true });
    }
  });

  if (numericScores.length === record.output.length) {
    for (let i = 1; i < numericScores.length; i += 1) {
      if (numericScores[i - 1] < numericScores[i]) {
        ok = false;
        issues.push({ checkId: 'normalized_scores', code: 'UNSORTED_SCORES', field: 'output', message: 'Output scores are not sorted descending.', mechanical: true });
        break;
      }
    }
    if (record.kind === 'classify' && numericScores.length > 0) {
      const clampedSum = numericScores.reduce((acc, s) => acc + Math.min(1, Math.max(0, s)), 0);
      if (clampedSum <= 0) {
        ok = false;
        issues.push({ checkId: 'normalized_scores', code: 'ZERO_SCORE_SUM', field: 'output', message: 'Classification scores sum to zero and cannot be normalized.', mechanical: false });
      } else {
        const rawSum = numericScores.reduce((acc, s) => acc + s, 0);
        if (rawSum < 0.99 || rawSum > 1.01) {
          ok = false;
          issues.push({ checkId: 'normalized_scores', code: 'UNNORMALIZED_SUM', field: 'output', message: `Classification scores sum to ${rawSum.toFixed(4)} instead of 1.`, mechanical: true });
        }
      }
    }
  }
  return ok;
}

function evaluateLabelsAndText(record: InferenceRecord, issues: VerificationIssue[]): boolean {
  if (record.kind === 'generate') {
    const out = record.output as { text?: unknown } | null;
    if (!out || typeof out !== 'object' || Array.isArray(out) || typeof out.text !== 'string') {
      issues.push({ checkId: 'clean_labels_and_text', code: 'MISSING_TEXT', field: 'output.text', message: 'Generated text is missing.', mechanical: false });
      return false;
    }
    const cleaned = cleanText(out.text);
    if (cleaned === '') {
      issues.push({ checkId: 'clean_labels_and_text', code: 'EMPTY_TEXT', field: 'output.text', message: 'Generated text is empty and cannot be guessed.', mechanical: false });
      return false;
    }
    if (out.text !== cleaned) {
      issues.push({ checkId: 'clean_labels_and_text', code: 'DIRTY_TEXT', field: 'output.text', message: 'Generated text contains control characters or surrounding whitespace.', mechanical: true });
      return false;
    }
    return true;
  }

  if (!Array.isArray(record.output)) return false;
  let ok = true;
  record.output.forEach((item, idx) => {
    const label = (item as { label?: unknown })?.label;
    if (typeof label !== 'string' || cleanText(label) === '') {
      ok = false;
      issues.push({ checkId: 'clean_labels_and_text', code: 'EMPTY_LABEL', field: `output[${idx}].label`, message: 'Item label is missing or empty and cannot be guessed.', mechanical: false });
    } else if (isDirtyText(label)) {
      ok = false;
      issues.push({ checkId: 'clean_labels_and_text', code: 'DIRTY_LABEL', field: `output[${idx}].label`, message: `Label "${JSON.stringify(label)}" has surrounding whitespace or control characters.`, mechanical: true });
    }
  });
  return ok;
}

function evaluateBboxes(record: InferenceRecord, issues: VerificationIssue[]): boolean {
  if (record.kind !== 'detect') return true;
  if (!Array.isArray(record.output)) return false;
  const { w, h } = getBounds(record);
  let ok = true;

  record.output.forEach((item, idx) => {
    const bbox = (item as { bbox?: unknown })?.bbox;
    if (!Array.isArray(bbox) || bbox.length !== 4 || bbox.some((v) => parseFiniteNum(v) === null)) {
      ok = false;
      issues.push({ checkId: 'valid_bbox_geometry', code: 'MALFORMED_BBOX', field: `output[${idx}].bbox`, message: 'BBox must contain 4 finite coordinates.', mechanical: false });
      return;
    }
    const [x1, y1, x2, y2] = bbox.map((v) => parseFiniteNum(v) as number);
    const nx1 = Math.min(Math.max(Math.min(x1, x2), 0), w);
    const nx2 = Math.min(Math.max(Math.max(x1, x2), 0), w);
    const ny1 = Math.min(Math.max(Math.min(y1, y2), 0), h);
    const ny2 = Math.min(Math.max(Math.max(y1, y2), 0), h);

    if (nx1 >= nx2 || ny1 >= ny2) {
      ok = false;
      issues.push({ checkId: 'valid_bbox_geometry', code: 'DEGENERATE_BBOX', field: `output[${idx}].bbox`, message: `BBox [${x1},${y1},${x2},${y2}] has zero or negative area.`, mechanical: false });
      return;
    }
    if (x1 > x2 || y1 > y2 || x1 < 0 || y1 < 0 || x2 > w || y2 > h || bbox.some((v) => typeof v === 'string')) {
      ok = false;
      issues.push({ checkId: 'valid_bbox_geometry', code: 'BBOX_ORDER_OR_BOUNDS', field: `output[${idx}].bbox`, message: `BBox [${x1},${y1},${x2},${y2}] requires coordinate ordering or clamping to [${w}, ${h}].`, mechanical: true });
    }
  });
  return ok;
}

function evaluateLatency(record: InferenceRecord, issues: VerificationIssue[]): boolean {
  if (record.latencyMs === undefined || record.latencyMs === null || record.latencyMs === '') {
    issues.push({ checkId: 'finite_latency_metadata', code: 'MISSING_LATENCY', field: 'latencyMs', message: 'latencyMs omitted; default to 0.', mechanical: true });
    return false;
  }
  const n = parseFiniteNum(record.latencyMs);
  if (n === null || n < 0) {
    issues.push({ checkId: 'finite_latency_metadata', code: 'INVALID_LATENCY', field: 'latencyMs', message: `latencyMs "${String(record.latencyMs)}" is invalid or negative.`, mechanical: false });
    return false;
  }
  if (typeof record.latencyMs === 'string') {
    issues.push({ checkId: 'finite_latency_metadata', code: 'STRING_LATENCY', field: 'latencyMs', message: `latencyMs "${record.latencyMs}" should be coerced to number.`, mechanical: true });
    return false;
  }
  return true;
}

export function verifyInferenceOutput(
  record: InferenceRecord,
  rubric: InferenceRubric = DEFAULT_INFERENCE_RUBRIC
): VerifyResult {
  const issues: VerificationIssue[] = [];
  const passMap: Record<RubricCheckSpec['id'], boolean> = {
    valid_envelope: evaluateEnvelope(record, issues),
    normalized_scores: evaluateScores(record, issues),
    clean_labels_and_text: evaluateLabelsAndText(record, issues),
    valid_bbox_geometry: evaluateBboxes(record, issues),
    finite_latency_metadata: evaluateLatency(record, issues),
  };

  const checkResults: CheckScore[] = rubric.checks.map((chk) => {
    const passed = Boolean(passMap[chk.id]);
    return {
      id: chk.id,
      weight: chk.weight,
      threshold: chk.threshold,
      earned: passed ? chk.weight : 0,
      passed,
    };
  });

  const score = checkResults.reduce((acc, c) => acc + c.earned, 0);
  return {
    recordId: record.id ?? 'unnamed',
    score,
    passThreshold: rubric.passThreshold,
    passed: score >= rubric.passThreshold && checkResults.every((c) => c.earned >= c.threshold),
    checkResults,
    issues,
  };
}

function applyMechanicalFixes(record: InferenceRecord, issues: VerificationIssue[]): string[] {
  const fixed: string[] = [];
  const mech = new Set(issues.filter((i) => i.mechanical).map((i) => i.code));

  if (mech.has('MODEL_WHITESPACE') && typeof record.model === 'string') {
    record.model = cleanText(record.model);
    fixed.push('trimmed model whitespace/control chars');
  }
  if (mech.has('MISSING_PROVIDER')) {
    record.provider = 'wasm';
    fixed.push('defaulted missing provider to wasm');
  } else if (mech.has('PROVIDER_CASE_OR_WS') && record.provider !== undefined) {
    record.provider = cleanText(String(record.provider)).toLowerCase();
    fixed.push(`normalized provider to ${record.provider}`);
  }

  if (mech.has('MISSING_LATENCY')) {
    record.latencyMs = 0;
    fixed.push('defaulted missing latencyMs to 0');
  } else if (mech.has('STRING_LATENCY')) {
    const parsed = parseFiniteNum(record.latencyMs);
    if (parsed !== null && parsed >= 0) {
      record.latencyMs = parsed;
      fixed.push('coerced latencyMs string to number');
    }
  }

  if (record.kind === 'generate' && record.output && typeof record.output === 'object' && !Array.isArray(record.output)) {
    const out = record.output as { text?: unknown; tokenIds?: unknown[] };
    if (mech.has('DIRTY_TEXT') && typeof out.text === 'string') {
      out.text = cleanText(out.text);
      fixed.push('trimmed control characters/whitespace from output.text');
    }
    if (mech.has('STRING_TOKEN_ID') && Array.isArray(out.tokenIds)) {
      out.tokenIds = out.tokenIds.map((tok) => {
        const n = parseFiniteNum(tok);
        return typeof tok === 'string' && n !== null && Number.isInteger(n) && n >= 0 ? n : tok;
      });
      fixed.push('coerced string tokenIds to integers');
    }
  }

  if ((record.kind === 'classify' || record.kind === 'detect') && Array.isArray(record.output)) {
    if (mech.has('DIRTY_LABEL')) {
      record.output.forEach((item) => {
        const row = item as { label?: unknown };
        if (typeof row.label === 'string') row.label = cleanText(row.label);
      });
      fixed.push('trimmed control characters/whitespace from labels');
    }

    if (mech.has('STRING_SCORE') || mech.has('SCORE_CLAMP_DRIFT')) {
      record.output.forEach((item) => {
        const row = item as { score?: unknown };
        const n = parseFiniteNum(row.score);
        if (n !== null && n >= -0.05 && n <= 1.05) {
          row.score = Math.min(1, Math.max(0, n));
        }
      });
      fixed.push('coerced and clamped numeric scores into [0,1]');
    }

    if (record.kind === 'classify' && mech.has('UNNORMALIZED_SUM')) {
      const nums = record.output.map((item) => parseFiniteNum((item as { score?: unknown }).score));
      if (nums.every((n): n is number => n !== null && n >= 0 && n <= 1)) {
        const total = nums.reduce((a, b) => a + b, 0);
        if (total > 0) {
          record.output.forEach((item, idx) => {
            (item as { score: number }).score = Number((nums[idx] / total).toFixed(6));
          });
          fixed.push('normalized classification score distribution to sum=1');
        }
      }
    }

    if (mech.has('UNSORTED_SCORES')) {
      const sortable = record.output.every((item) => parseFiniteNum((item as { score?: unknown }).score) !== null);
      if (sortable) {
        record.output.sort((a, b) => ((b as { score: number }).score) - ((a as { score: number }).score));
        fixed.push('sorted outputs by descending score');
      }
    }

    if (record.kind === 'detect' && mech.has('BBOX_ORDER_OR_BOUNDS')) {
      const { w, h } = getBounds(record);
      record.output.forEach((item) => {
        const row = item as { bbox?: unknown };
        if (!Array.isArray(row.bbox) || row.bbox.length !== 4) return;
        const coords = row.bbox.map((v) => parseFiniteNum(v));
        if (coords.some((v): v is null => v === null)) return;
        const [x1, y1, x2, y2] = coords as number[];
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

export function repairInferenceOutput(
  record: InferenceRecord,
  rubric: InferenceRubric = DEFAULT_INFERENCE_RUBRIC,
  maxRounds?: number
): RepairResult {
  const cap = Math.max(1, Math.min(3, maxRounds ?? rubric.maxRounds ?? 3));
  const working = deepClone(record);
  const initialResult = verifyInferenceOutput(working, rubric);
  let current = initialResult;
  const ledger: RepairLedgerEntry[] = [];

  for (let round = 1; round <= cap; round += 1) {
    if (current.passed || !current.issues.some((i) => i.mechanical)) {
      break;
    }
    const fixesApplied = applyMechanicalFixes(working, current.issues);
    const nextResult = verifyInferenceOutput(working, rubric);
    const humanReport = nextResult.issues
      .filter((i) => !i.mechanical)
      .map((i) => `${i.field}: ${i.message}`);

    ledger.push({
      recordId: nextResult.recordId,
      round,
      scoreBefore: current.score,
      scoreAfter: nextResult.score,
      passed: nextResult.passed,
      fixesApplied,
      humanReport,
    });
    current = nextResult;
    if (fixesApplied.length === 0) break;
  }

  const finalHumanReport = current.issues
    .filter((i) => !i.mechanical)
    .map((i) => `${i.field}: ${i.message}`);

  return {
    record: working,
    initialResult,
    finalResult: current,
    passed: current.passed,
    rounds: ledger.length,
    ledger,
    ledgerLines: ledger.map((entry) => JSON.stringify(entry)),
    humanReport: finalHumanReport,
    requiresHumanReview: finalHumanReport.length > 0 || !current.passed,
  };
}

export function runVerifyRepairBatch(
  records: InferenceRecord[],
  rubric: InferenceRubric = DEFAULT_INFERENCE_RUBRIC
): BatchEvalSummary {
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
    ledgerLines,
  };
}
