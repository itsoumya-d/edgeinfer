// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

export type InvoiceMatchErrorCode = 'EMPTY_INPUT' | 'MALFORMED_INPUT' | 'SOURCE_ERROR';

export class InvoiceMatchError extends Error {
  readonly code: InvoiceMatchErrorCode;

  constructor(code: InvoiceMatchErrorCode, message: string) {
    super(`[${code}] ${message}`);
    this.name = 'InvoiceMatchError';
    this.code = code;
  }
}

export type InvoiceDiscrepancy =
  | 'duplicate_invoice'
  | 'vendor_mismatch'
  | 'po_mismatch'
  | 'currency_mismatch'
  | 'qty_exceeds_ordered'
  | 'qty_exceeds_received'
  | 'price_variance'
  | 'total_mismatch';

export interface PurchaseOrderRecord {
  poId: string;
  vendorId: string;
  currency: string;
  orderedQty: number;
  receivedQty: number;
  unitPriceCents: number;
}

export interface InvoiceRecord {
  invoiceId: string;
  poId: string;
  vendorId: string;
  currency: string;
  billedQty: number;
  billedUnitPriceCents: number;
  taxCents: number;
  totalCents: number;
}

export interface InvoiceMatchOptions {
  purchaseOrder?: PurchaseOrderRecord;
  erpLoader?: (poId: string) => PurchaseOrderRecord | null;
  priceToleranceBps?: number;
  seenInvoiceIds?: ReadonlySet<string>;
}

export interface InvoiceMatchVerdict {
  invoiceId: string;
  poId: string;
  decision: 'approve' | 'hold';
  netCents: number;
  discrepancies: InvoiceDiscrepancy[];
}

export interface InvoiceMatchSuiteSummary {
  total: number;
  approvedCount: number;
  heldCount: number;
  verdicts: InvoiceMatchVerdict[];
}

const CURRENCY_RE = /^[A-Z]{3}$/;

function reqText(val: unknown, field: string, emptyCode: InvoiceMatchErrorCode = 'EMPTY_INPUT'): string {
  if (typeof val !== 'string' || !val.trim()) {
    throw new InvoiceMatchError(emptyCode, `${field} must be a non-empty string`);
  }
  return val.trim();
}

function reqCurrency(val: unknown, field: string): string {
  const code = typeof val === 'string' ? val.trim().toUpperCase() : '';
  if (!CURRENCY_RE.test(code)) {
    throw new InvoiceMatchError('MALFORMED_INPUT', `${field} must be a 3-letter ISO currency code`);
  }
  return code;
}

function reqNonNegInt(val: unknown, field: string): number {
  if (typeof val !== 'number' || !Number.isInteger(val) || val < 0) {
    throw new InvoiceMatchError('MALFORMED_INPUT', `${field} must be a non-negative integer`);
  }
  return val;
}

export function matchInvoiceThreeWay(
  invoice: InvoiceRecord,
  options: InvoiceMatchOptions = {}
): InvoiceMatchVerdict {
  if (!invoice || typeof invoice !== 'object') {
    throw new InvoiceMatchError('MALFORMED_INPUT', 'invoice must be an object');
  }
  const invoiceId = reqText(invoice.invoiceId, 'invoice.invoiceId');
  const poId = reqText(invoice.poId, 'invoice.poId');
  const vendorId = reqText(invoice.vendorId, 'invoice.vendorId');
  const invCurrency = reqCurrency(invoice.currency, 'invoice.currency');
  const billedQty = reqNonNegInt(invoice.billedQty, 'invoice.billedQty');
  const billedUnitPriceCents = reqNonNegInt(invoice.billedUnitPriceCents, 'invoice.billedUnitPriceCents');
  const taxCents = reqNonNegInt(invoice.taxCents, 'invoice.taxCents');
  const totalCents = reqNonNegInt(invoice.totalCents, 'invoice.totalCents');

  const toleranceBps = options.priceToleranceBps ?? 200;
  if (!Number.isInteger(toleranceBps) || toleranceBps < 0 || toleranceBps > 10000) {
    throw new InvoiceMatchError('MALFORMED_INPUT', 'priceToleranceBps must be an integer tolerance in [0, 10000]');
  }

  let po: PurchaseOrderRecord | null | undefined = options.purchaseOrder;
  if (options.erpLoader) {
    try {
      po = options.erpLoader(poId);
    } catch (err) {
      throw new InvoiceMatchError('SOURCE_ERROR', `erpLoader failed for ${poId}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  if (!po || typeof po !== 'object') {
    throw new InvoiceMatchError('SOURCE_ERROR', `Purchase order ${poId} not found`);
  }

  const poCurrency = reqCurrency(po.currency, 'purchaseOrder.currency');
  const orderedQty = reqNonNegInt(po.orderedQty, 'purchaseOrder.orderedQty');
  const receivedQty = reqNonNegInt(po.receivedQty, 'purchaseOrder.receivedQty');
  const poUnitPriceCents = reqNonNegInt(po.unitPriceCents, 'purchaseOrder.unitPriceCents');

  const discrepancies: InvoiceDiscrepancy[] = [];
  if (options.seenInvoiceIds?.has(invoiceId)) discrepancies.push('duplicate_invoice');
  if (vendorId !== reqText(po.vendorId, 'purchaseOrder.vendorId', 'MALFORMED_INPUT')) discrepancies.push('vendor_mismatch');
  if (poId !== reqText(po.poId, 'purchaseOrder.poId', 'MALFORMED_INPUT')) discrepancies.push('po_mismatch');
  if (invCurrency !== poCurrency) discrepancies.push('currency_mismatch');
  if (billedQty > orderedQty) discrepancies.push('qty_exceeds_ordered');
  if (billedQty > receivedQty) discrepancies.push('qty_exceeds_received');

  const priceDiff = Math.abs(billedUnitPriceCents - poUnitPriceCents);
  const priceLimit = Math.floor((poUnitPriceCents * toleranceBps) / 10000);
  if (priceDiff > priceLimit) discrepancies.push('price_variance');

  const netCents = billedQty * billedUnitPriceCents;
  if (netCents + taxCents !== totalCents) discrepancies.push('total_mismatch');

  return {
    invoiceId,
    poId,
    decision: discrepancies.length === 0 ? 'approve' : 'hold',
    netCents,
    discrepancies,
  };
}

export function evaluateInvoiceMatchSuite(
  cases: Array<{ invoice: InvoiceRecord } & InvoiceMatchOptions>
): InvoiceMatchSuiteSummary {
  if (!Array.isArray(cases) || cases.length === 0) {
    throw new InvoiceMatchError('EMPTY_INPUT', 'Invoice match suite must be a non-empty array');
  }
  const verdicts = cases.map(({ invoice, ...opts }) => matchInvoiceThreeWay(invoice, opts));
  const approvedCount = verdicts.filter((v) => v.decision === 'approve').length;
  return {
    total: verdicts.length,
    approvedCount,
    heldCount: verdicts.length - approvedCount,
    verdicts,
  };
}
