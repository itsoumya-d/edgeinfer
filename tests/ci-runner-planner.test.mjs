// SPDX-License-Identifier: MIT
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const { planCiPipeline, CiRunnerPlanError } = await import(pathToFileURL(join(__dirname, '../dist/index.mjs')).href);

const baseSpec = (overrides = {}) => ({
  pipelineId: 'polyglot-ci-v1',
  isForkPullRequest: false,
  policy: { maxJobDurationSec: 300, requireEphemeralForSecrets: true, disallowSecretForkExposure: true },
  runnerPools: [
    { name: 'cpu-ephemeral', maxReplicas: 4, cpuPerRunner: 8, memoryGiBPerRunner: 16, ephemeral: true, hasGpu: false },
    { name: 'gpu-ephemeral', maxReplicas: 1, cpuPerRunner: 8, memoryGiBPerRunner: 32, ephemeral: true, hasGpu: true },
  ],
  jobs: [
    { id: 'lint', dependsOn: [], estimatedDurationSec: 60, cpuCores: 2, memoryGiB: 4, runnerPool: 'cpu-ephemeral' },
    { id: 'unit-ts', dependsOn: [], estimatedDurationSec: 120, cpuCores: 4, memoryGiB: 8, runnerPool: 'cpu-ephemeral' },
    { id: 'unit-py', dependsOn: [], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: 'cpu-ephemeral' },
    { id: 'integration', dependsOn: ['unit-ts', 'unit-py'], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: 'cpu-ephemeral' },
    { id: 'build', dependsOn: ['lint'], estimatedDurationSec: 90, cpuCores: 4, memoryGiB: 8, runnerPool: 'cpu-ephemeral' },
    { id: 'release', dependsOn: ['integration', 'build'], estimatedDurationSec: 30, cpuCores: 2, memoryGiB: 4, runnerPool: 'cpu-ephemeral', needsSecrets: true },
  ],
  ...overrides,
});

describe('CI/CD pipeline and runner planner', () => {
  test('1. normal case plans parallel waves and computes speedup over serial baseline', async () => {
    const plan = await planCiPipeline(baseSpec());
    assert.equal(plan.approved, true);
    assert.equal(plan.serialDurationSec, 480);
    assert.equal(plan.criticalPathSec, 240);
    assert.equal(plan.speedup, 2);
    assert.equal(plan.waves.length, 3);
    assert.equal(plan.peakRunnersByPool['cpu-ephemeral'], 3);
    assert.match(plan.deterministicChecksum, /^[0-9a-f]{16}$/);
  });

  test('2. empty input rejects blank pipelineId, empty jobs, or empty runnerPools', async () => {
    await assert.rejects(() => planCiPipeline(baseSpec({ pipelineId: '  ' })), (e) => e instanceof CiRunnerPlanError && e.code === 'EMPTY_INPUT');
    await assert.rejects(() => planCiPipeline(baseSpec({ jobs: [] })), (e) => e instanceof CiRunnerPlanError && e.code === 'EMPTY_INPUT');
    await assert.rejects(() => planCiPipeline(baseSpec({ runnerPools: [] })), (e) => e instanceof CiRunnerPlanError && e.code === 'EMPTY_INPUT');
  });

  test('3. malformed input rejects duplicates, unknown refs, invalid metrics, and cycles', async () => {
    await assert.rejects(() => planCiPipeline(baseSpec({ jobs: [baseSpec().jobs[0], baseSpec().jobs[0]] })), (e) => e instanceof CiRunnerPlanError && e.code === 'MALFORMED_INPUT');
    await assert.rejects(() => planCiPipeline(baseSpec({ jobs: [{ ...baseSpec().jobs[0], dependsOn: ['missing'] }] })), (e) => e instanceof CiRunnerPlanError && e.code === 'MALFORMED_INPUT');
    await assert.rejects(() => planCiPipeline(baseSpec({ jobs: [{ ...baseSpec().jobs[0], runnerPool: 'unknown-pool' }] })), (e) => e instanceof CiRunnerPlanError && e.code === 'MALFORMED_INPUT');
    await assert.rejects(() => planCiPipeline(baseSpec({ jobs: [{ ...baseSpec().jobs[0], cpuCores: 0 }] })), (e) => e instanceof CiRunnerPlanError && e.code === 'MALFORMED_INPUT');
    const cycle = baseSpec({ jobs: [{ ...baseSpec().jobs[0], id: 'a', dependsOn: ['b'] }, { ...baseSpec().jobs[0], id: 'b', dependsOn: ['a'] }] });
    await assert.rejects(() => planCiPipeline(cycle), (e) => e instanceof CiRunnerPlanError && e.code === 'CYCLE_DETECTED');
  });

  test('4. boundary values pass at exact resource and duration limits and flag +1 over', async () => {
    const exact = await planCiPipeline(baseSpec({ jobs: [{ id: 'edge', dependsOn: [], estimatedDurationSec: 300, cpuCores: 8, memoryGiB: 16, runnerPool: 'cpu-ephemeral' }] }));
    assert.equal(exact.approved, true);
    const over = await planCiPipeline(baseSpec({ jobs: [{ id: 'edge', dependsOn: [], estimatedDurationSec: 301, cpuCores: 9, memoryGiB: 16, runnerPool: 'cpu-ephemeral' }] }));
    assert.equal(over.approved, false);
    const codes = new Set(over.findings.map((f) => f.code));
    assert.ok(codes.has('CAPACITY_MISMATCH') && codes.has('DURATION_LIMIT_EXCEEDED'));
  });

  test('5. policy guardrails catch all 5 defects vs 0 on unvalidated baseline', async () => {
    const spec = baseSpec({
      isForkPullRequest: true,
      runnerPools: [{ name: 'static-cpu', maxReplicas: 1, cpuPerRunner: 4, memoryGiBPerRunner: 8, ephemeral: false, hasGpu: false }],
      jobs: [
        { id: 'sec-a', dependsOn: [], estimatedDurationSec: 301, cpuCores: 2, memoryGiB: 4, runnerPool: 'static-cpu', needsSecrets: true, usesGpu: true },
        { id: 'par-b', dependsOn: [], estimatedDurationSec: 60, cpuCores: 2, memoryGiB: 4, runnerPool: 'static-cpu' },
      ],
    });
    const plan = await planCiPipeline(spec);
    assert.equal(plan.approved, false);
    assert.deepEqual([...new Set(plan.findings.map((f) => f.code))].sort(), ['CAPACITY_MISMATCH', 'DURATION_LIMIT_EXCEEDED', 'NON_EPHEMERAL_SECRET_RUNNER', 'POOL_OVER_CAPACITY', 'SECRET_FORK_EXPOSURE']);
  });

  test('6. dependency failure surfaces PROBE_FAILED on throw or invalid capacity', async () => {
    await assert.rejects(() => planCiPipeline(baseSpec(), async () => { throw new Error('controller timeout'); }), (e) => e instanceof CiRunnerPlanError && e.code === 'PROBE_FAILED' && /controller timeout/.test(e.message));
    await assert.rejects(() => planCiPipeline(baseSpec(), async () => ({ availableReplicas: -1 })), (e) => e instanceof CiRunnerPlanError && e.code === 'PROBE_FAILED');
    const throttled = await planCiPipeline(baseSpec(), async () => ({ availableReplicas: 2 }));
    assert.equal(throttled.approved, false);
    assert.ok(throttled.findings.some((f) => f.code === 'POOL_OVER_CAPACITY'));
  });

  test('7. property invariant: topological order, criticalPath <= serial, order-independent checksum', async () => {
    const a = await planCiPipeline(baseSpec());
    const b = await planCiPipeline(baseSpec({ jobs: [...baseSpec().jobs].reverse() }));
    assert.equal(a.deterministicChecksum, b.deterministicChecksum);
    assert.ok(a.criticalPathSec <= a.serialDurationSec);
    const waveIndex = new Map();
    for (const w of a.waves) for (const id of w.jobIds) waveIndex.set(id, w.index);
    for (const j of baseSpec().jobs) for (const dep of j.dependsOn) assert.ok(waveIndex.get(j.id) > waveIndex.get(dep));
  });
});
