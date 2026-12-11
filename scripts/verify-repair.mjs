#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
function argValue(flag, fallback = null) {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}

const inputPath = argValue('--input', 'scripts/fixtures/inference-eval.json');
const rubricPath = argValue('--rubric', 'rubric.json');
const ledgerPath = argValue('--ledger', '');
const verifyOnly = args.includes('--verify-only');

let dist;
try {
  dist = await import(pathToFileURL(new URL('../dist/index.mjs', import.meta.url).pathname).href);
} catch (err) {
  console.error('Missing built dist/index.mjs. Run `npm run build` first.');
  process.exit(2);
}

const rubric = JSON.parse(readFileSync(rubricPath, 'utf8'));
const rawRecords = JSON.parse(readFileSync(inputPath, 'utf8'));
const records = Array.isArray(rawRecords) ? rawRecords : [rawRecords];

if (verifyOnly) {
  const results = records.map((r) => dist.verifyInferenceOutput(r, rubric));
  const passed = results.filter((r) => r.passed).length;
  const mean = results.length
    ? (results.reduce((s, r) => s + r.score, 0) / results.length).toFixed(2)
    : '0.00';
  console.log(JSON.stringify({ mode: 'verify-only', total: results.length, passed, meanScore: Number(mean) }));
  process.exit(0);
}

const summary = dist.runVerifyRepairBatch(records, rubric);
if (ledgerPath) {
  mkdirSync(dirname(ledgerPath), { recursive: true });
  writeFileSync(ledgerPath, summary.ledgerLines.join('\n') + (summary.ledgerLines.length ? '\n' : ''), 'utf8');
}

console.log(JSON.stringify({
  mode: 'verify-and-repair',
  total: summary.total,
  passedBefore: summary.passedBefore,
  passedAfter: summary.passedAfter,
  meanScoreBefore: summary.meanScoreBefore,
  meanScoreAfter: summary.meanScoreAfter,
  humanReviewCount: summary.humanReviewCount,
  ledgerRounds: summary.ledgerLines.length,
  humanItems: summary.results
    .filter((r) => r.humanReport.length > 0)
    .map((r) => ({ id: r.finalResult.recordId, score: r.finalResult.score, humanReport: r.humanReport })),
}, null, 2));
