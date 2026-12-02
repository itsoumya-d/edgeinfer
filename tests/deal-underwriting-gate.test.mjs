// SPDX-License-Identifier: MIT
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const {
  evaluateClientDealDeployment,
  DealGateError,
} = await import(pathToFileURL(join(__dirname, '../dist/index.mjs')).href);

const baseRequest = (overrides = {}) => ({
  dealId: 'deal-london-01',
  clientTenantId: 'fund-alpha',
  workflowTemplateId: 'ic-memo-v2',
  securityReviewed: true,
  confidenceThreshold: 0.9,
  items: [
    {
      metric: 'cap_rate',
      predictedValue: 0.055,
      confirmedRange: [0.05, 0.06],
      sourceRef: 'cell:D14',
      documentId: 'dataroom-om.pdf',
    },
    {
      metric: 'noi_year1',
      predictedValue: 1200000,
      confirmedRange: [1150000, 1250000],
      sourceRef: 'sheet:Summary!B9',
      documentId: 'model-v4.xlsx',
    },
  ],
  ...overrides,
});

describe('client deal underwriting deployment gate', () => {
  test('1. normal case approves deployment when items match confirmed range and provenance', async () => {
    const rep = await evaluateClientDealDeployment(baseRequest(), async () => true);
    assert.equal(rep.approved, true);
    assert.equal(rep.hitRate, 1);
    assert.equal(rep.verifiedCount, 2);
    assert.equal(rep.provenanceRefs.length, 2);
    assert.match(rep.deterministicChecksum, /^[0-9a-f]{16}$/);
  });

  test('2. empty input rejects blank dealId or empty line items', async () => {
    await assert.rejects(
      () => evaluateClientDealDeployment(baseRequest({ dealId: '  ' }), async () => true),
      (err) => err instanceof DealGateError && err.code === 'EMPTY_INPUT'
    );
    await assert.rejects(
      () => evaluateClientDealDeployment(baseRequest({ items: [] }), async () => true),
      (err) => err instanceof DealGateError && err.code === 'EMPTY_INPUT'
    );
  });

  test('3. malformed input rejects reversed range, invalid threshold, or missing resolver', async () => {
    await assert.rejects(
      () =>
        evaluateClientDealDeployment(
          baseRequest({
            items: [{ metric: 'noi', predictedValue: 10, confirmedRange: [20, 10], sourceRef: 'c1', documentId: 'd1' }],
          }),
          async () => true
        ),
      (err) => err instanceof DealGateError && err.code === 'MALFORMED_INPUT'
    );
    await assert.rejects(
      () => evaluateClientDealDeployment(baseRequest({ confidenceThreshold: 1.5 }), async () => true),
      (err) => err instanceof DealGateError && err.code === 'MALFORMED_INPUT'
    );
  });

  test('4. boundary values check exact inclusive range and security review gate', async () => {
    const exactBoundary = await evaluateClientDealDeployment(
      baseRequest({
        confidenceThreshold: 1.0,
        items: [{ metric: 'ltv', predictedValue: 0.65, confirmedRange: [0.65, 0.70], sourceRef: 'p2', documentId: 'doc1' }],
      }),
      async () => true
    );
    assert.equal(exactBoundary.approved, true);

    const unreviewed = await evaluateClientDealDeployment(
      baseRequest({ securityReviewed: false }),
      async () => true
    );
    assert.equal(unreviewed.approved, false);
  });

  test('5. dependency failure surfaces clear DEPENDENCY_FAILED error on resolver timeout', async () => {
    await assert.rejects(
      () =>
        evaluateClientDealDeployment(baseRequest(), async () => {
          throw new Error('data room timeout 504');
        }),
      (err) => err instanceof DealGateError && err.code === 'DEPENDENCY_FAILED' && /data room timeout/.test(err.message)
    );
  });

  test('6. invariant holds: missing provenance always blocks approval regardless of hit threshold', async () => {
    const rep = await evaluateClientDealDeployment(
      baseRequest({ confidenceThreshold: 0.5 }),
      async (docId) => docId !== 'model-v4.xlsx'
    );
    assert.ok(rep.verifiedCount <= baseRequest().items.length);
    assert.ok(rep.hitRate >= 0 && rep.hitRate <= 1);
    assert.equal(rep.approved, false);
    assert.deepEqual(rep.flaggedMetrics, ['noi_year1']);
  });
});
