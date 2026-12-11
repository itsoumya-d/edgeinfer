// SPDX-License-Identifier: MIT
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, '..');
const rubric = JSON.parse(readFileSync(join(repoRoot, 'rubric.json'), 'utf8'));
const evalFixture = JSON.parse(
  readFileSync(join(repoRoot, 'scripts/fixtures/inference-eval.json'), 'utf8')
);

const {
  verifyInferenceOutput,
  repairInferenceOutput,
  runVerifyRepairBatch,
} = await import(pathToFileURL(join(repoRoot, 'dist/index.mjs')).href);

describe('edgeinfer verify-and-repair loop', () => {
  test('verifyInferenceOutput scores clean classify, detect, and generate outputs at 100', () => {
    const cleanClassify = verifyInferenceOutput(evalFixture[0], rubric);
    assert.equal(cleanClassify.score, 100);
    assert.equal(cleanClassify.passed, true);
    assert.equal(cleanClassify.issues.length, 0);

    const cleanDetect = verifyInferenceOutput(evalFixture[1], rubric);
    assert.equal(cleanDetect.score, 100);
    assert.equal(cleanDetect.passed, true);

    const cleanGenerate = verifyInferenceOutput(
      {
        id: 'clean-gen',
        kind: 'generate',
        model: 'smollm2-360m-q4',
        provider: 'wasm',
        latencyMs: 12.5,
        output: { text: 'OK', tokenIds: [10, 20] },
      },
      rubric
    );
    assert.equal(cleanGenerate.score, 100);
    assert.equal(cleanGenerate.passed, true);
  });

  test('repairInferenceOutput fixes broken mechanical fixture under threshold in <= 3 rounds with JSONL ledger', () => {
    const broken = {
      id: 'broken-mech-1',
      kind: 'detect',
      model: ' yolov8n\n',
      provider: ' WebGPU ',
      latencyMs: '18.4',
      output: [
        { label: ' box\t', score: '0.82', bbox: [0.9, 0.7, 0.2, 0.1] },
      ],
    };

    const initial = verifyInferenceOutput(broken, rubric);
    assert.ok(initial.score < rubric.passThreshold, `expected initial score < ${rubric.passThreshold}, got ${initial.score}`);
    assert.equal(initial.passed, false);

    const repaired = repairInferenceOutput(broken, rubric);
    assert.equal(repaired.passed, true);
    assert.equal(repaired.finalResult.score, 100);
    assert.ok(repaired.rounds >= 1 && repaired.rounds <= 3);
    assert.equal(repaired.ledger.length, repaired.rounds);
    assert.equal(repaired.ledgerLines.length, repaired.rounds);
    assert.deepEqual(repaired.humanReport, []);
    assert.equal(repaired.record.model, 'yolov8n');
    assert.equal(repaired.record.provider, 'webgpu');
    assert.equal(repaired.record.latencyMs, 18.4);
    assert.deepEqual(repaired.record.output[0].bbox, [0.2, 0.1, 0.9, 0.7]);

    for (const line of repaired.ledgerLines) {
      const parsed = JSON.parse(line);
      assert.equal(parsed.recordId, 'broken-mech-1');
      assert.ok(parsed.scoreAfter >= parsed.scoreBefore);
      assert.ok(Array.isArray(parsed.fixesApplied));
    }
  });

  test('repairInferenceOutput reports non-mechanical faults for human review and leaves broken values untouched', () => {
    const nonMech = {
      id: 'non-mech-fault',
      kind: 'detect',
      model: '',
      provider: 'webgpu',
      latencyMs: -15,
      imageWidth: 100,
      imageHeight: 100,
      output: [
        { label: '   ', score: -2.0, bbox: [25, 10, 25, 60] },
      ],
    };

    const res = repairInferenceOutput(nonMech, rubric);
    assert.equal(res.passed, false);
    assert.equal(res.requiresHumanReview, true);
    assert.ok(res.humanReport.length >= 4);
    assert.equal(res.record.model, '');
    assert.equal(res.record.latencyMs, -15);
    assert.equal(res.record.output[0].label, '   ');
    assert.equal(res.record.output[0].score, -2.0);
    assert.deepEqual(res.record.output[0].bbox, [25, 10, 25, 60]);
  });

  test('repairInferenceOutput respects maxRounds cap of 3 and handles generate/classify edge faults', () => {
    const batch = runVerifyRepairBatch(evalFixture, rubric);
    assert.equal(batch.total, 12);
    assert.equal(batch.passedBefore, 2);
    assert.equal(batch.passedAfter, 10);
    assert.equal(batch.humanReviewCount, 2);
    assert.ok(batch.meanScoreAfter > batch.meanScoreBefore);
    assert.ok(batch.ledgerLines.length >= 8);
    for (const line of batch.ledgerLines) {
      const parsed = JSON.parse(line);
      assert.ok(parsed.round >= 1 && parsed.round <= 3);
    }

    const emptyGen = repairInferenceOutput(
      {
        id: 'empty-gen',
        kind: 'generate',
        model: 'smollm2',
        output: { text: '   ', tokenIds: [-1] },
      },
      rubric,
      10
    );
    assert.equal(emptyGen.passed, false);
    assert.equal(emptyGen.record.output.text, '   ');
    assert.deepEqual(emptyGen.record.output.tokenIds, [-1]);
    assert.ok(emptyGen.humanReport.some((h) => h.includes('output.text')));
  });
});
