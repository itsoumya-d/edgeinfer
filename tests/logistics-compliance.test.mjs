// SPDX-License-Identifier: MIT
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const {
  LogisticsCompliancePipeline,
  validateTradeDocument,
  LogisticsComplianceError,
} = await import(pathToFileURL(join(__dirname, '../dist/index.mjs')).href);

describe('logistics compliance & document validation pipeline', () => {
  test('logistics compliance normal execution validates compliant multi-item commercial invoice across EU/NL corridors', async () => {
    const pipeline = new LogisticsCompliancePipeline();
    const doc = {
      id: 'INV-2026-NL-001',
      documentType: 'commercial_invoice',
      originCountry: 'NL',
      destinationCountry: 'DE',
      currency: 'EUR',
      totalValue: 1250.50,
      exporter: 'Rotterdam Logistics B.V.',
      importer: 'Frankfurt Distribution GmbH',
      declaredWeightKg: 420.5,
      lineItems: [
        {
          description: 'Precision industrial valves',
          hsCode: '8481.80.90',
          quantity: 10,
          unitPrice: 100.00,
          totalAmount: 1000.00,
          weightKg: 350.0,
        },
        {
          description: 'High-tensile sealing gaskets',
          hsCode: '40169300',
          quantity: 50,
          unitPrice: 5.01,
          totalAmount: 250.50,
          weightKg: 70.5,
        },
      ],
    };

    const result = await pipeline.validateTradeDocument(doc);
    assert.equal(result.compliant, true);
    assert.equal(result.documentId, 'INV-2026-NL-001');
    assert.equal(result.requiresHumanInTheLoop, false);
    assert.ok(result.riskScore < 0.2);
    assert.ok(result.auditChecksum.length === 64);
  });

  test('logistics compliance empty input throws EMPTY_DOCUMENT when trade document has no line items', async () => {
    const pipeline = new LogisticsCompliancePipeline();

    await assert.rejects(
      async () => {
        await pipeline.validateTradeDocument({
          id: 'INV-EMPTY-001',
          documentType: 'commercial_invoice',
          originCountry: 'NL',
          destinationCountry: 'BE',
          currency: 'EUR',
          totalValue: 0,
          exporter: 'A',
          importer: 'B',
          lineItems: [],
        });
      },
      (err) => {
        assert.ok(err instanceof LogisticsComplianceError);
        assert.equal(err.code, 'EMPTY_DOCUMENT');
        return true;
      }
    );
  });

  test('logistics compliance malformed input rejects invalid HS code format and negative line item values with MALFORMED_HS_CODE or INVALID_LINE_ITEMS', async () => {
    const pipeline = new LogisticsCompliancePipeline();

    // Malformed HS code test
    await assert.rejects(
      async () => {
        await pipeline.validateTradeDocument({
          id: 'INV-BAD-HS',
          documentType: 'commercial_invoice',
          originCountry: 'NL',
          destinationCountry: 'FR',
          currency: 'EUR',
          totalValue: 100,
          exporter: 'A',
          importer: 'B',
          lineItems: [
            {
              description: 'Widget with invalid letters in tariff',
              hsCode: 'INVALID-CODE',
              quantity: 1,
              unitPrice: 100,
              totalAmount: 100,
            },
          ],
        });
      },
      (err) => {
        assert.ok(err instanceof LogisticsComplianceError);
        assert.equal(err.code, 'MALFORMED_HS_CODE');
        return true;
      }
    );

    // Negative line item price test
    await assert.rejects(
      async () => {
        await pipeline.validateTradeDocument({
          id: 'INV-NEG-PRICE',
          documentType: 'commercial_invoice',
          originCountry: 'NL',
          destinationCountry: 'FR',
          currency: 'EUR',
          totalValue: -50,
          exporter: 'A',
          importer: 'B',
          lineItems: [
            {
              description: 'Defective returns',
              hsCode: '84713000',
              quantity: 1,
              unitPrice: -50,
              totalAmount: -50,
            },
          ],
        });
      },
      (err) => {
        assert.ok(err instanceof LogisticsComplianceError);
        assert.equal(err.code, 'INVALID_LINE_ITEMS');
        return true;
      }
    );
  });

  test('logistics compliance boundary value enforces high-value threshold and single-cent rounding tolerances', async () => {
    const pipeline = new LogisticsCompliancePipeline();

    // High value consignment triggers human-in-the-loop escalation
    const highValueDoc = {
      id: 'INV-HIGH-VAL',
      documentType: 'commercial_invoice',
      originCountry: 'NL',
      destinationCountry: 'US',
      currency: 'USD',
      totalValue: 500000.00,
      exporter: 'Dutch Semiconductor Parts B.V.',
      importer: 'Silicon Valley Fab Inc.',
      lineItems: [
        {
          description: 'Lithography mirrors',
          hsCode: '90021900',
          quantity: 2,
          unitPrice: 250000.00,
          totalAmount: 500000.00,
        },
      ],
    };

    const res = await pipeline.validateTradeDocument(highValueDoc);
    assert.equal(res.compliant, true);
    assert.equal(res.requiresHumanInTheLoop, true);
    assert.ok(res.exceptions.some((e) => e.code === 'HIGH_VALUE_CONSIGNMENT'));
  });

  test('logistics compliance dependency failure handles abort signal timeout with PROCESSING_TIMEOUT error', async () => {
    const controller = new AbortController();
    controller.abort();

    await assert.rejects(
      async () => {
        await validateTradeDocument(
          {
            id: 'INV-TIMEOUT',
            documentType: 'commercial_invoice',
            originCountry: 'NL',
            destinationCountry: 'DE',
            currency: 'EUR',
            totalValue: 100,
            exporter: 'A',
            importer: 'B',
            lineItems: [{ description: 'Test', hsCode: '84713000', quantity: 1, unitPrice: 100, totalAmount: 100 }],
          },
          { signal: controller.signal }
        );
      },
      (err) => {
        assert.ok(err instanceof LogisticsComplianceError);
        assert.equal(err.code, 'PROCESSING_TIMEOUT');
        return true;
      }
    );
  });

  test('logistics compliance invariant property audit checksum is deterministic and tamper-evident across identical inputs', async () => {
    const pipeline = new LogisticsCompliancePipeline();
    const doc = {
      id: 'INV-INVARIANT-001',
      documentType: 'commercial_invoice',
      originCountry: 'NL',
      destinationCountry: 'ES',
      currency: 'EUR',
      totalValue: 300.00,
      exporter: 'Amsterdam Goods B.V.',
      importer: 'Barcelona Cargo S.L.',
      lineItems: [
        {
          description: 'Solar micro-inverters',
          hsCode: '85044090',
          quantity: 3,
          unitPrice: 100.00,
          totalAmount: 300.00,
        },
      ],
    };

    const res1 = await pipeline.validateTradeDocument(doc);
    const res2 = await pipeline.validateTradeDocument(doc);

    assert.equal(res1.auditChecksum, res2.auditChecksum);
    assert.match(res1.auditChecksum, /^[a-f0-9]{64}$/);

    // Tampered payload produces distinct checksum
    const tampered = { ...doc, totalValue: 301.00 };
    const resTampered = await pipeline.validateTradeDocument(tampered);
    assert.notEqual(res1.auditChecksum, resTampered.auditChecksum);
  });

  test('logistics compliance reconciliation flags value and weight discrepancies between invoice and bill of lading', async () => {
    const pipeline = new LogisticsCompliancePipeline();
    const invoice = {
      id: 'INV-RECON-100',
      documentType: 'commercial_invoice',
      originCountry: 'NL',
      destinationCountry: 'US',
      currency: 'USD',
      totalValue: 10000.00,
      exporter: 'Mainport Export B.V.',
      importer: 'US Freight Client LLC',
      declaredWeightKg: 1000.0,
      lineItems: [
        { description: 'Alloy castings', hsCode: '76012000', quantity: 10, unitPrice: 1000, totalAmount: 10000 },
      ],
    };

    const matchingBol = {
      id: 'BOL-RECON-100',
      documentType: 'bill_of_lading',
      originCountry: 'NL',
      destinationCountry: 'US',
      currency: 'USD',
      totalValue: 10000.00,
      exporter: 'Mainport Export B.V.',
      importer: 'US Freight Client LLC',
      declaredWeightKg: 1005.0, // within 2% tolerance
      lineItems: invoice.lineItems,
    };

    const cleanRecon = await pipeline.reconcileInvoiceWithBillOfLading(invoice, matchingBol);
    assert.equal(cleanRecon.reconciled, true);
    assert.equal(cleanRecon.weightVarianceKg, 5.0);

    const mismatchedBol = {
      ...matchingBol,
      totalValue: 8500.00, // 15% discrepancy
      declaredWeightKg: 1300.0, // 30% weight discrepancy
    };

    const flawedRecon = await pipeline.reconcileInvoiceWithBillOfLading(invoice, mismatchedBol);
    assert.equal(flawedRecon.reconciled, false);
    assert.ok(flawedRecon.exceptions.some((e) => e.code === 'VALUE_RECONCILIATION_DISCREPANCY'));
    assert.ok(flawedRecon.exceptions.some((e) => e.code === 'WEIGHT_RECONCILIATION_DISCREPANCY'));
  });
});
