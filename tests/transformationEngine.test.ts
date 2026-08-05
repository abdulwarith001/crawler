import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { z } from 'zod';
import { TransformationEngine } from '../src/engine/transformationEngine.js';
import { Transformer } from '../src/transformers/transformer.js';
import { JsonWriter } from '../src/storage/jsonWriter.js';

const ProductSchema = z.object({
  brand: z.string(),
  price: z.number().positive(),
});

type ProductRecord = z.infer<typeof ProductSchema>;

class BrandCapitalizer implements Transformer<any> {
  readonly name = 'BrandCapitalizer';
  transform(record: any) {
    if (!record.brand) return record;
    const lower = record.brand.toLowerCase();
    return { ...record, brand: lower.charAt(0).toUpperCase() + lower.slice(1) };
  }
}

class PriceParser implements Transformer<any> {
  readonly name = 'PriceParser';
  transform(record: any) {
    if (typeof record.price !== 'string') return record;
    return { ...record, price: parseFloat(record.price.replace(/[^0-9.]/g, '')) };
  }
}

describe('TransformationEngine', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'transform_engine_tmp');
  const inputFile = path.join(tmpDir, 'generators.json');
  const outputFile = path.join(tmpDir, 'generators.cleaned.json');

  afterEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  const rawRecords = [
    { brand: 'FIRMAN', price: '₦420,000' },
    { brand: 'HONDA', price: '₦850,000' },
  ];

  it('should read JSON dataset, run transformer pipeline sequentially, and save cleaned output JSON file', async () => {
    await JsonWriter.write(inputFile, rawRecords);

    const engine = new TransformationEngine<ProductRecord>();
    const stats = await engine.run({
      input: inputFile,
      output: outputFile,
      transformers: [new BrandCapitalizer(), new PriceParser()],
      schema: ProductSchema,
    });

    expect(stats.totalRecordsRead).toBe(2);
    expect(stats.transformedCount).toBe(2);
    expect(stats.skippedCount).toBe(0);

    const fileContent = await fs.readFile(outputFile, 'utf-8');
    const parsed = JSON.parse(fileContent);

    expect(parsed).toEqual([
      { brand: 'Firman', price: 420000 },
      { brand: 'Honda', price: 850000 },
    ]);
  });
});
