// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath
//
// Autonomous Document & Logistics Compliance Verification Pipeline.
// Coordinates multi-corridor trade document processing, invoice validation,
// HS code classification, exception management, and human-in-the-loop escalation.

export type TradeDocumentType =
  | 'commercial_invoice'
  | 'bill_of_lading'
  | 'customs_declaration'
  | 'packing_list';

export interface TradeLineItem {
  readonly description: string;
  readonly hsCode: string;
  readonly quantity: number;
  readonly unitPrice: number;
  readonly totalAmount: number;
  readonly weightKg?: number;
}

export interface TradeDocument {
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

export type LogisticsComplianceErrorCode =
  | 'EMPTY_DOCUMENT'
  | 'INVALID_LINE_ITEMS'
  | 'MALFORMED_HS_CODE'
  | 'CORRIDOR_SANCTION_VIOLATION'
  | 'RECONCILIATION_MISMATCH'
  | 'PROCESSING_TIMEOUT';

export class LogisticsComplianceError extends Error {
  readonly code: LogisticsComplianceErrorCode;
  readonly documentId?: string;
  readonly field?: string;

  constructor(
    code: LogisticsComplianceErrorCode,
    message: string,
    documentId?: string,
    field?: string
  ) {
    super(`[${code}] ${message}${documentId ? ` (doc: ${documentId})` : ''}`);
    this.name = 'LogisticsComplianceError';
    this.code = code;
    this.documentId = documentId;
    this.field = field;
  }
}

export interface ValidationException {
  readonly code: string;
  readonly severity: 'info' | 'warning' | 'critical' | 'human_review_required';
  readonly message: string;
  readonly field?: string;
}

export interface ComplianceAuditReport {
  readonly documentId: string;
  readonly documentType: TradeDocumentType;
  readonly compliant: boolean;
  readonly riskScore: number;
  readonly exceptions: readonly ValidationException[];
  readonly requiresHumanInTheLoop: boolean;
  readonly auditChecksum: string;
  readonly processedAt: string;
}

export interface ReconciliationReport {
  readonly reconciled: boolean;
  readonly invoiceId: string;
  readonly billOfLadingId: string;
  readonly valueVariance: number;
  readonly weightVarianceKg: number;
  readonly exceptions: readonly ValidationException[];
  readonly auditChecksum: string;
}

export interface ComplianceRule {
  readonly ruleId: string;
  readonly sanctionedCorridors?: readonly string[];
  readonly prohibitedHsPrefixes?: readonly string[];
  readonly maxHighRiskThreshold?: number;
  readonly tolerancePercent?: number;
}

async function computeAuditChecksum(payload: string): Promise<string> {
  if (typeof globalThis.crypto?.subtle !== 'undefined') {
    const encoder = new TextEncoder();
    const data = encoder.encode(payload);
    const hashBuffer = await globalThis.crypto.subtle.digest('SHA-256', data);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    return hashArray.map((b) => b.toString(16).padStart(2, '0')).join('');
  }
  let hash = 0x811c9dc5;
  for (let i = 0; i < payload.length; i++) {
    hash ^= payload.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(64, '0');
}

export class LogisticsCompliancePipeline {
  private readonly rules: readonly ComplianceRule[];

  constructor(rules?: readonly ComplianceRule[]) {
    this.rules = rules ?? [
      {
        ruleId: 'global-standard-corridor',
        sanctionedCorridors: ['XX', 'ZZ'],
        prohibitedHsPrefixes: ['9301', '9302', '9306'],
        maxHighRiskThreshold: 0.65,
        tolerancePercent: 0.02,
      },
    ];
  }

  async validateTradeDocument(
    doc: TradeDocument,
    options?: { timeoutMs?: number; signal?: AbortSignal }
  ): Promise<ComplianceAuditReport> {
    if (options?.signal?.aborted) {
      throw new LogisticsComplianceError(
        'PROCESSING_TIMEOUT',
        'Compliance validation aborted by signal',
        doc?.id
      );
    }

    if (!doc || !doc.id) {
      throw new LogisticsComplianceError(
        'EMPTY_DOCUMENT',
        'Trade document or document ID is missing',
        doc?.id
      );
    }

    if (!doc.lineItems || doc.lineItems.length === 0) {
      throw new LogisticsComplianceError(
        'EMPTY_DOCUMENT',
        'Trade document must contain at least one line item',
        doc.id,
        'lineItems'
      );
    }

    // Check corridor sanctions
    for (const rule of this.rules) {
      if (
        rule.sanctionedCorridors?.includes(doc.originCountry) ||
        rule.sanctionedCorridors?.includes(doc.destinationCountry)
      ) {
        throw new LogisticsComplianceError(
          'CORRIDOR_SANCTION_VIOLATION',
          `Trade corridor between ${doc.originCountry} and ${doc.destinationCountry} is restricted`,
          doc.id,
          'corridor'
        );
      }
    }

    const exceptions: ValidationException[] = [];
    let calculatedTotal = 0;

    for (let i = 0; i < doc.lineItems.length; i++) {
      const item = doc.lineItems[i];
      if (!item.hsCode || !/^\d{4,10}$/.test(item.hsCode.replace(/[.\s]/g, ''))) {
        throw new LogisticsComplianceError(
          'MALFORMED_HS_CODE',
          `Line item ${i + 1} (${item.description}) contains invalid HS code: "${item.hsCode}"`,
          doc.id,
          `lineItems[${i}].hsCode`
        );
      }

      if (item.quantity <= 0 || item.unitPrice < 0) {
        throw new LogisticsComplianceError(
          'INVALID_LINE_ITEMS',
          `Line item ${i + 1} has non-positive quantity (${item.quantity}) or negative price (${item.unitPrice})`,
          doc.id,
          `lineItems[${i}].quantity`
        );
      }

      // Check prohibited HS code prefixes
      const cleanedHs = item.hsCode.replace(/[.\s]/g, '');
      for (const rule of this.rules) {
        if (rule.prohibitedHsPrefixes?.some((prefix) => cleanedHs.startsWith(prefix))) {
          exceptions.push({
            code: 'PROHIBITED_HS_CODE',
            severity: 'human_review_required',
            message: `HS code ${item.hsCode} requires strict dual-use/arms review`,
            field: `lineItems[${i}].hsCode`,
          });
        }
      }

      const expectedItemTotal = Math.round(item.quantity * item.unitPrice * 100) / 100;
      if (Math.abs(item.totalAmount - expectedItemTotal) > 0.05) {
        exceptions.push({
          code: 'LINE_ITEM_TOTAL_MISMATCH',
          severity: 'warning',
          message: `Item amount ${item.totalAmount} does not equal qty * price (${expectedItemTotal})`,
          field: `lineItems[${i}].totalAmount`,
        });
      }

      calculatedTotal += item.totalAmount;
    }

    calculatedTotal = Math.round(calculatedTotal * 100) / 100;
    if (Math.abs(calculatedTotal - doc.totalValue) > 0.1) {
      exceptions.push({
        code: 'TOTAL_VALUE_DISCREPANCY',
        severity: 'critical',
        message: `Sum of line items (${calculatedTotal}) differs from declared total (${doc.totalValue})`,
        field: 'totalValue',
      });
    }

    // High value threshold trigger
    if (doc.totalValue >= 500000) {
      exceptions.push({
        code: 'HIGH_VALUE_CONSIGNMENT',
        severity: 'human_review_required',
        message: `Consignment value exceeds standard automated clearance threshold (${doc.totalValue} ${doc.currency})`,
        field: 'totalValue',
      });
    }

    // Risk scoring
    let riskScore = 0.05;
    for (const ex of exceptions) {
      if (ex.severity === 'critical') riskScore += 0.45;
      else if (ex.severity === 'human_review_required') riskScore += 0.35;
      else if (ex.severity === 'warning') riskScore += 0.15;
    }
    riskScore = Math.min(1.0, Math.round(riskScore * 100) / 100);

    const requiresHumanInTheLoop =
      riskScore >= 0.5 ||
      exceptions.some((e) => e.severity === 'human_review_required' || e.severity === 'critical');

    const auditPayload = JSON.stringify({
      id: doc.id,
      docType: doc.documentType,
      origin: doc.originCountry,
      dest: doc.destinationCountry,
      total: doc.totalValue,
      itemsCount: doc.lineItems.length,
      riskScore,
      requiresHumanInTheLoop,
      exceptionCount: exceptions.length,
    });

    const auditChecksum = await computeAuditChecksum(auditPayload);

    return {
      documentId: doc.id,
      documentType: doc.documentType,
      compliant: exceptions.filter((e) => e.severity === 'critical').length === 0,
      riskScore,
      exceptions,
      requiresHumanInTheLoop,
      auditChecksum,
      processedAt: new Date().toISOString(),
    };
  }

  async reconcileInvoiceWithBillOfLading(
    invoice: TradeDocument,
    bol: TradeDocument,
    options?: { tolerancePercent?: number }
  ): Promise<ReconciliationReport> {
    if (!invoice || !bol) {
      throw new LogisticsComplianceError(
        'EMPTY_DOCUMENT',
        'Both invoice and bill of lading must be provided for reconciliation'
      );
    }

    const tolerance = options?.tolerancePercent ?? 0.02;
    const exceptions: ValidationException[] = [];

    const valueVariance = Math.round(Math.abs(invoice.totalValue - bol.totalValue) * 100) / 100;
    const allowedValueDelta = invoice.totalValue * tolerance;
    if (valueVariance > allowedValueDelta) {
      exceptions.push({
        code: 'VALUE_RECONCILIATION_DISCREPANCY',
        severity: 'human_review_required',
        message: `Value discrepancy of ${valueVariance} exceeds ${tolerance * 100}% tolerance`,
        field: 'totalValue',
      });
    }

    let weightVarianceKg = 0;
    if (invoice.declaredWeightKg !== undefined && bol.declaredWeightKg !== undefined) {
      weightVarianceKg = Math.round(Math.abs(invoice.declaredWeightKg - bol.declaredWeightKg) * 100) / 100;
      const allowedWeightDelta = invoice.declaredWeightKg * tolerance;
      if (weightVarianceKg > allowedWeightDelta) {
        exceptions.push({
          code: 'WEIGHT_RECONCILIATION_DISCREPANCY',
          severity: 'warning',
          message: `Weight variance of ${weightVarianceKg} kg exceeds ${tolerance * 100}% threshold`,
          field: 'declaredWeightKg',
        });
      }
    }

    const reconciled = exceptions.filter((e) => e.severity === 'human_review_required').length === 0;

    const payload = JSON.stringify({
      inv: invoice.id,
      bol: bol.id,
      valueVariance,
      weightVarianceKg,
      reconciled,
    });
    const auditChecksum = await computeAuditChecksum(payload);

    return {
      reconciled,
      invoiceId: invoice.id,
      billOfLadingId: bol.id,
      valueVariance,
      weightVarianceKg,
      exceptions,
      auditChecksum,
    };
  }
}

export async function validateTradeDocument(
  doc: TradeDocument,
  options?: { timeoutMs?: number; signal?: AbortSignal }
): Promise<ComplianceAuditReport> {
  const pipeline = new LogisticsCompliancePipeline();
  return pipeline.validateTradeDocument(doc, options);
}
