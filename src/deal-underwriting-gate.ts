// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

export type DealGateErrorCode =
  | 'EMPTY_INPUT'
  | 'MALFORMED_INPUT'
  | 'DEPENDENCY_FAILED';

export class DealGateError extends Error {
  readonly code: DealGateErrorCode;

  constructor(code: DealGateErrorCode, message: string) {
    super(`[${code}] ${message}`);
    this.name = 'DealGateError';
    this.code = code;
  }
}

export interface TransactionLineItem {
  metric: string;
  predictedValue: number;
  confirmedRange: [number, number];
  sourceRef: string;
  documentId: string;
}

export interface UnderwritingRequest {
  dealId: string;
  clientTenantId: string;
  workflowTemplateId: string;
  items: TransactionLineItem[];
  securityReviewed: boolean;
  confidenceThreshold?: number;
}

export interface UnderwritingReport {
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

export type DealSourceResolver = (
  documentId: string,
  sourceRef: string
) => Promise<boolean>;

function stableDigest(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= ch + i;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

export async function evaluateClientDealDeployment(
  request: UnderwritingRequest,
  sourceResolver: DealSourceResolver
): Promise<UnderwritingReport> {
  if (!request || typeof request !== 'object') {
    throw new DealGateError('MALFORMED_INPUT', 'UnderwritingRequest must be an object');
  }
  if (!request.dealId?.trim() || !request.clientTenantId?.trim() || !request.workflowTemplateId?.trim()) {
    throw new DealGateError('EMPTY_INPUT', 'dealId, clientTenantId, and workflowTemplateId must be non-empty');
  }
  if (!Array.isArray(request.items) || request.items.length === 0) {
    throw new DealGateError('EMPTY_INPUT', 'items must be a non-empty array');
  }
  if (typeof sourceResolver !== 'function') {
    throw new DealGateError('MALFORMED_INPUT', 'sourceResolver must be a function');
  }

  const threshold = request.confidenceThreshold ?? 0.9;
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    throw new DealGateError('MALFORMED_INPUT', 'confidenceThreshold must be within (0, 1]');
  }

  let verifiedCount = 0;
  let missingProvenance = false;
  const flaggedMetrics: string[] = [];
  const provenanceRefs: string[] = [];

  for (const item of request.items) {
    if (
      !item.metric?.trim() ||
      !item.sourceRef?.trim() ||
      !item.documentId?.trim() ||
      !Number.isFinite(item.predictedValue) ||
      !Array.isArray(item.confirmedRange) ||
      item.confirmedRange.length !== 2 ||
      !Number.isFinite(item.confirmedRange[0]) ||
      !Number.isFinite(item.confirmedRange[1]) ||
      item.confirmedRange[0] > item.confirmedRange[1]
    ) {
      throw new DealGateError('MALFORMED_INPUT', `Malformed line item: ${item?.metric || 'unknown'}`);
    }

    let sourceValid: boolean;
    try {
      sourceValid = await sourceResolver(item.documentId, item.sourceRef);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new DealGateError('DEPENDENCY_FAILED', `Data room resolver failed for ${item.documentId}: ${msg}`);
    }

    const inBand =
      item.predictedValue >= item.confirmedRange[0] &&
      item.predictedValue <= item.confirmedRange[1];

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
    `${request.dealId}|${request.clientTenantId}|${verifiedCount}|${hitRate}|${provenanceRefs.join(',')}`
  );
  const summary = approved
    ? `Deal ${request.dealId} cleared deployment (${verifiedCount}/${request.items.length} within band)`
    : `Deal ${request.dealId} held for review (${flaggedMetrics.length} flagged metrics)`;

  return {
    dealId: request.dealId,
    clientTenantId: request.clientTenantId,
    hitRate,
    verifiedCount,
    flaggedMetrics,
    provenanceRefs,
    approved,
    deterministicChecksum: checksum,
    summary,
  };
}
