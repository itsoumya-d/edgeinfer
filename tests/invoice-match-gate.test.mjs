import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const mod = require(join(__dirname, '..', 'dist', 'index.js'));
const { InvoiceMatchError, matchInvoiceThreeWay, evaluateInvoiceMatchSuite } = mod;

const BASE_PO = {
  poId: 'PO-100',
  vendorId: 'V-01',
  currency: 'EUR',
  orderedQty: 100,
  receivedQty: 100,
  unitPriceCents: 1500,
};

const BASE_INV = {
  invoiceId: 'INV-100',
  poId: 'PO-100',
  vendorId: 'V-01',
  currency: 'EUR',
  billedQty: 100,
  billedUnitPriceCents: 1500,
  taxCents: 28500, // 19% on 150000
  totalCents: 178500,
};

describe('invoice-match-gate', () => {
  test('normal case: approves exact 3-way match', () => {
    const res = matchInvoiceThreeWay(BASE_INV, { purchaseOrder: BASE_PO });
    assert.equal(res.decision, 'approve');
    assert.deepEqual(res.discrepancies, []);
    assert.equal(res.netCents, 150000);
  });

  test('empty input: rejects empty suite and blank identifiers', () => {
    assert.throws(() => evaluateInvoiceMatchSuite([]), (err) => err instanceof InvoiceMatchError && err.code === 'EMPTY_INPUT');
    assert.throws(
      () => matchInvoiceThreeWay({ ...BASE_INV, invoiceId: '   ' }, { purchaseOrder: BASE_PO }),
      (err) => err instanceof InvoiceMatchError && err.code === 'EMPTY_INPUT'
    );
  });

  test('malformed input: rejects float cents, invalid currency, negative qty, and bad tolerance', () => {
    assert.throws(() => matchInvoiceThreeWay({ ...BASE_INV, billedUnitPriceCents: 15.5 }, { purchaseOrder: BASE_PO }), /integer/);
    assert.throws(() => matchInvoiceThreeWay({ ...BASE_INV, currency: 'EU' }, { purchaseOrder: BASE_PO }), /currency/);
    assert.throws(() => matchInvoiceThreeWay({ ...BASE_INV, billedQty: -1 }, { purchaseOrder: BASE_PO }), /integer/);
    assert.throws(() => matchInvoiceThreeWay(BASE_INV, { purchaseOrder: BASE_PO, priceToleranceBps: 10001 }), /tolerance/);
  });

  test('boundary values: approves at exact tolerance bps and flags 1 cent over', () => {
    const atEdge = matchInvoiceThreeWay(
      { ...BASE_INV, billedUnitPriceCents: 1530, totalCents: 181500 },
      { purchaseOrder: BASE_PO, priceToleranceBps: 200 }
    );
    assert.equal(atEdge.decision, 'approve');
    const oneOver = matchInvoiceThreeWay(
      { ...BASE_INV, billedUnitPriceCents: 1531, totalCents: 181600 },
      { purchaseOrder: BASE_PO, priceToleranceBps: 200 }
    );
    assert.equal(oneOver.decision, 'hold');
    assert.ok(oneOver.discrepancies.includes('price_variance'));
  });

  test('dependency failure: wraps erpLoader error and missing PO as SOURCE_ERROR', () => {
    assert.throws(
      () => matchInvoiceThreeWay(BASE_INV, { erpLoader: () => { throw new Error('ERP timeout'); } }),
      (err) => err instanceof InvoiceMatchError && err.code === 'SOURCE_ERROR'
    );
    assert.throws(
      () => matchInvoiceThreeWay(BASE_INV, { erpLoader: () => null }),
      (err) => err instanceof InvoiceMatchError && err.code === 'SOURCE_ERROR'
    );
  });

  test('invariant & 8-case suite: catches duplicates, math, vendor, currency, qty, and price faults', () => {
    const cases = [
      { invoice: BASE_INV, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-DUP' }, purchaseOrder: BASE_PO, seenInvoiceIds: new Set(['INV-DUP']) },
      { invoice: { ...BASE_INV, invoiceId: 'INV-VEN', vendorId: 'V-99' }, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-CUR', currency: 'USD' }, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-QTY', billedQty: 101, totalCents: 180000 }, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-PRC', billedUnitPriceCents: 1900, totalCents: 218500 }, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-SUM', totalCents: 178501 }, purchaseOrder: BASE_PO },
      { invoice: { ...BASE_INV, invoiceId: 'INV-TAX', taxCents: 0, totalCents: 150000 }, purchaseOrder: { ...BASE_PO, receivedQty: 50 } },
    ];
    const summary = evaluateInvoiceMatchSuite(cases);
    assert.equal(summary.total, 8);
    assert.equal(summary.approvedCount, 1);
    assert.equal(summary.heldCount, 7);
    assert.equal(summary.total, summary.approvedCount + summary.heldCount);
    assert.ok(summary.verdicts[1].discrepancies.includes('duplicate_invoice'));
    assert.ok(summary.verdicts[2].discrepancies.includes('vendor_mismatch'));
    assert.ok(summary.verdicts[3].discrepancies.includes('currency_mismatch'));
    assert.ok(summary.verdicts[4].discrepancies.includes('qty_exceeds_received'));
    assert.ok(summary.verdicts[5].discrepancies.includes('price_variance'));
    assert.ok(summary.verdicts[6].discrepancies.includes('total_mismatch'));
    assert.ok(summary.verdicts[7].discrepancies.includes('qty_exceeds_received'));
    for (const v of summary.verdicts) {
      assert.equal(v.decision === 'approve', v.discrepancies.length === 0);
    }
  });
});
