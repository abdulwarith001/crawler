import { describe, it, expect } from 'vitest';
import { Transformer } from '../src/transformers/transformer.js';

interface SampleRecord {
  brand?: string;
  price?: string | number;
  currency?: string;
}

class TestBrandTransformer implements Transformer<SampleRecord> {
  readonly name = 'TestBrandTransformer';

  transform(record: SampleRecord): SampleRecord {
    if (!record.brand) return record;
    // Capitalize brand (FIRMAN -> Firman)
    const lower = record.brand.toLowerCase();
    const capitalized = lower.charAt(0).toUpperCase() + lower.slice(1);
    return { ...record, brand: capitalized };
  }
}

class TestPriceTransformer implements Transformer<SampleRecord> {
  readonly name = 'TestPriceTransformer';

  transform(record: SampleRecord): SampleRecord {
    if (typeof record.price !== 'string') return record;
    const cleanNumber = parseFloat(record.price.replace(/[^0-9.]/g, ''));
    return {
      ...record,
      price: cleanNumber,
      currency: 'NGN',
    };
  }
}

describe('Transformer Interface & Pipeline Chaining', () => {
  const brandTransformer = new TestBrandTransformer();
  const priceTransformer = new TestPriceTransformer();

  it('should transform individual record properties correctly', () => {
    const rawRecord: SampleRecord = { brand: 'FIRMAN', price: '₦420,000' };

    const step1 = brandTransformer.transform(rawRecord);
    expect(step1).toEqual({ brand: 'Firman', price: '₦420,000' });

    const step2 = priceTransformer.transform(step1);
    expect(step2).toEqual({ brand: 'Firman', price: 420000, currency: 'NGN' });
  });

  it('should sequentially chain multiple transformers without mutating original input', () => {
    const rawRecord: SampleRecord = { brand: 'HONDA', price: '$1,200.00' };
    const transformers: Transformer<SampleRecord>[] = [brandTransformer, priceTransformer];

    let current = rawRecord;
    for (const t of transformers) {
      current = t.transform(current) as SampleRecord;
    }

    expect(current).toEqual({
      brand: 'Honda',
      price: 1200,
      currency: 'NGN',
    });
    // Original raw record remains unmutated
    expect(rawRecord).toEqual({ brand: 'HONDA', price: '$1,200.00' });
  });
});
