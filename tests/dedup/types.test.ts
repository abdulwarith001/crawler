import { describe, it, expect } from 'vitest';
import { DedupReportSchema } from '../../src/dedup/types/index.js';

describe('Deduplication Engine Types & Schema', () => {
  it('should validate a valid DedupReport payload', () => {
    const validReport = {
      documentsProcessed: 100,
      exactDuplicates: 10,
      nearDuplicates: 5,
      uniqueDocuments: 85,
      removalPercentage: 15,
      perStrategyBreakdown: {
        ExactHashStrategy: 10,
        SimHashStrategy: 5,
      },
      durationMs: 120,
    };

    const parsed = DedupReportSchema.parse(validReport);
    expect(parsed.documentsProcessed).toBe(100);
    expect(parsed.uniqueDocuments).toBe(85);
    expect(parsed.removalPercentage).toBe(15);
  });

  it('should reject invalid negative metrics in DedupReport', () => {
    const invalidReport = {
      documentsProcessed: -5,
      exactDuplicates: 0,
      nearDuplicates: 0,
      uniqueDocuments: 0,
      removalPercentage: 0,
      perStrategyBreakdown: {},
      durationMs: 0,
    };

    expect(() => DedupReportSchema.parse(invalidReport)).toThrow();
  });
});
