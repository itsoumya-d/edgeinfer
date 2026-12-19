// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

export type CiRunnerPlanErrorCode = 'EMPTY_INPUT' | 'MALFORMED_INPUT' | 'CYCLE_DETECTED' | 'PROBE_FAILED';

/** Typed error with remediation context for CI pipeline planning. */
export class CiRunnerPlanError extends Error {
  readonly code: CiRunnerPlanErrorCode;
  constructor(code: CiRunnerPlanErrorCode, message: string) {
    super(message);
    this.name = 'CiRunnerPlanError';
    this.code = code;
  }
}

export interface CiJobSpec {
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

export interface RunnerPoolSpec {
  name: string;
  maxReplicas: number;
  cpuPerRunner: number;
  memoryGiBPerRunner: number;
  ephemeral: boolean;
  hasGpu?: boolean;
}

export interface CiPipelineSpec {
  pipelineId: string;
  isForkPullRequest?: boolean;
  jobs: CiJobSpec[];
  runnerPools: RunnerPoolSpec[];
  policy: { maxJobDurationSec: number; requireEphemeralForSecrets: boolean; disallowSecretForkExposure: boolean };
}

export interface RunnerCapacityProbeResult { availableReplicas: number; }
export type RunnerCapacityProbe = (poolName: string) => Promise<RunnerCapacityProbeResult>;

export interface CiFinding {
  code: 'SECRET_FORK_EXPOSURE' | 'NON_EPHEMERAL_SECRET_RUNNER' | 'CAPACITY_MISMATCH' | 'DURATION_LIMIT_EXCEEDED' | 'POOL_OVER_CAPACITY';
  jobId: string;
  message: string;
}

export interface CiWave { index: number; jobIds: string[]; durationSec: number; }

export interface CiPipelinePlan {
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

const pos = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n > 0;

function fnv1aHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5 ^ 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193);
    h2 = Math.imul(h2 ^ (ch + i), 0x01000193);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0');
}

function validateSpec(spec: CiPipelineSpec) {
  if (!spec || typeof spec.pipelineId !== 'string' || !spec.pipelineId.trim()) throw new CiRunnerPlanError('EMPTY_INPUT', 'pipelineId must be a non-empty string.');
  if (!Array.isArray(spec.jobs) || spec.jobs.length === 0) throw new CiRunnerPlanError('EMPTY_INPUT', 'jobs must contain at least one CI job.');
  if (!Array.isArray(spec.runnerPools) || spec.runnerPools.length === 0) throw new CiRunnerPlanError('EMPTY_INPUT', 'runnerPools must contain at least one pool.');
  if (!spec.policy || !pos(spec.policy.maxJobDurationSec)) throw new CiRunnerPlanError('MALFORMED_INPUT', 'policy.maxJobDurationSec must be > 0.');

  const poolMap = new Map<string, RunnerPoolSpec>();
  for (const pool of spec.runnerPools) {
    if (!pool.name?.trim() || poolMap.has(pool.name)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Invalid or duplicate runner pool '${pool.name}'.`);
    if (!Number.isInteger(pool.maxReplicas) || pool.maxReplicas < 1) throw new CiRunnerPlanError('MALFORMED_INPUT', `Pool '${pool.name}' maxReplicas must be an integer >= 1.`);
    if (!pos(pool.cpuPerRunner) || !pos(pool.memoryGiBPerRunner)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Pool '${pool.name}' CPU and memory must be > 0.`);
    poolMap.set(pool.name, pool);
  }

  const jobMap = new Map<string, CiJobSpec>();
  for (const job of spec.jobs) {
    if (!job.id?.trim() || jobMap.has(job.id)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Invalid or duplicate job id '${job.id}'.`);
    if (!pos(job.estimatedDurationSec) || !pos(job.cpuCores) || !pos(job.memoryGiB)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Job '${job.id}' duration, cpuCores, and memoryGiB must be > 0.`);
    if (!poolMap.has(job.runnerPool)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Job '${job.id}' references unknown runner pool '${job.runnerPool}'.`);
    jobMap.set(job.id, job);
  }

  for (const job of spec.jobs) {
    for (const dep of job.dependsOn) {
      if (!jobMap.has(dep)) throw new CiRunnerPlanError('MALFORMED_INPUT', `Job '${job.id}' depends on unknown job '${dep}'.`);
    }
  }
  return { jobMap, poolMap };
}

function buildWaves(jobMap: Map<string, CiJobSpec>): CiWave[] {
  const inDegree = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  for (const job of jobMap.values()) {
    const deps = [...new Set(job.dependsOn)];
    inDegree.set(job.id, deps.length);
    for (const dep of deps) {
      const list = dependents.get(dep) ?? [];
      list.push(job.id);
      dependents.set(dep, list);
    }
  }
  const waves: CiWave[] = [];
  let remaining = jobMap.size;
  let ready = [...inDegree.entries()].filter(([, d]) => d === 0).map(([id]) => id).sort();
  while (ready.length > 0) {
    const durationSec = Math.max(...ready.map((id) => jobMap.get(id)!.estimatedDurationSec));
    waves.push({ index: waves.length, jobIds: ready, durationSec });
    remaining -= ready.length;
    const next: string[] = [];
    for (const id of ready) {
      for (const n of dependents.get(id) ?? []) {
        const deg = inDegree.get(n)! - 1;
        inDegree.set(n, deg);
        if (deg === 0) next.push(n);
      }
    }
    ready = next.sort();
  }
  if (remaining > 0) throw new CiRunnerPlanError('CYCLE_DETECTED', 'CI job graph contains a dependency cycle; break the cycle and retry.');
  return waves;
}

/** Validate CI DAGs, enforce runner security/capacity policies, and plan parallel waves. */
export async function planCiPipeline(spec: CiPipelineSpec, probeRunner?: RunnerCapacityProbe): Promise<CiPipelinePlan> {
  const { jobMap, poolMap } = validateSpec(spec);
  const waves = buildWaves(jobMap);
  const findings: CiFinding[] = [];
  const sortedJobs = [...jobMap.values()].sort((a, b) => a.id.localeCompare(b.id));

  for (const job of sortedJobs) {
    const pool = poolMap.get(job.runnerPool)!;
    if (job.needsSecrets && spec.isForkPullRequest && spec.policy.disallowSecretForkExposure) {
      findings.push({ code: 'SECRET_FORK_EXPOSURE', jobId: job.id, message: `Job '${job.id}' accesses secrets on a fork pull request.` });
    }
    if (job.needsSecrets && !pool.ephemeral && spec.policy.requireEphemeralForSecrets) {
      findings.push({ code: 'NON_EPHEMERAL_SECRET_RUNNER', jobId: job.id, message: `Job '${job.id}' requires an ephemeral runner pool when using secrets.` });
    }
    if (job.cpuCores > pool.cpuPerRunner || job.memoryGiB > pool.memoryGiBPerRunner || (job.usesGpu && !pool.hasGpu)) {
      findings.push({ code: 'CAPACITY_MISMATCH', jobId: job.id, message: `Job '${job.id}' exceeds resources of pool '${pool.name}'.` });
    }
    if (job.estimatedDurationSec > spec.policy.maxJobDurationSec) {
      findings.push({ code: 'DURATION_LIMIT_EXCEEDED', jobId: job.id, message: `Job '${job.id}' duration ${job.estimatedDurationSec}s exceeds policy ${spec.policy.maxJobDurationSec}s.` });
    }
  }

  const peakRunnersByPool: Record<string, number> = {};
  for (const wave of waves) {
    const counts: Record<string, number> = {};
    for (const id of wave.jobIds) counts[jobMap.get(id)!.runnerPool] = (counts[jobMap.get(id)!.runnerPool] ?? 0) + 1;
    for (const [p, n] of Object.entries(counts)) peakRunnersByPool[p] = Math.max(peakRunnersByPool[p] ?? 0, n);
  }

  const usedPools = Object.keys(peakRunnersByPool).sort();
  for (const poolName of usedPools) {
    let available = poolMap.get(poolName)!.maxReplicas;
    if (probeRunner) {
      let res: RunnerCapacityProbeResult;
      try { res = await probeRunner(poolName); } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        throw new CiRunnerPlanError('PROBE_FAILED', `Runner probe failed for pool '${poolName}': ${msg}. Check runner controller health.`);
      }
      if (!res || !Number.isInteger(res.availableReplicas) || res.availableReplicas < 0) {
        throw new CiRunnerPlanError('PROBE_FAILED', `Runner probe returned invalid availableReplicas for pool '${poolName}'.`);
      }
      available = Math.min(available, res.availableReplicas);
    }
    if (peakRunnersByPool[poolName] > available) {
      findings.push({ code: 'POOL_OVER_CAPACITY', jobId: '*', message: `Pool '${poolName}' needs ${peakRunnersByPool[poolName]} parallel runners, only ${available} available.` });
    }
  }

  const serialDurationSec = sortedJobs.reduce((acc, j) => acc + j.estimatedDurationSec, 0);
  const criticalPathSec = waves.reduce((acc, w) => acc + w.durationSec, 0);
  const canonical = JSON.stringify({ pipelineId: spec.pipelineId, waves, peakRunnersByPool: Object.fromEntries(usedPools.map((k) => [k, peakRunnersByPool[k]])), findings });
  return { pipelineId: spec.pipelineId, approved: findings.length === 0, waves, serialDurationSec, criticalPathSec, speedup: Number((serialDurationSec / criticalPathSec).toFixed(2)), peakRunnersByPool, findings, deterministicChecksum: fnv1aHex(canonical) };
}
