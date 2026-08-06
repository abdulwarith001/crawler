import { describe, it, expect } from 'vitest';
import { TransformedWikiDocSchema } from '../../../src/transformers/wikipedia/types/index.js';

describe('Wikipedia Transformer Domain Types & Zod Schemas', () => {
  it('should validate complete TransformedWikiDoc schema payload', () => {
    const docData = {
      id: 'wiki-operating_system',
      source: 'wikipedia' as const,
      title: 'Operating System',
      url: 'https://en.wikipedia.org/wiki/Operating_system',
      text: 'Title:\nOperating System\n\nSummary:\nAn operating system manages computer hardware...',
      metadata: {
        transformedAt: '2026-08-06T15:52:00.000Z',
        totalSectionsIncluded: 5,
        totalTablesIncluded: 1,
        totalLines: 80,
        estimatedTokens: 400,
      },
    };

    const parsed = TransformedWikiDocSchema.parse(docData);
    expect(parsed.id).toBe('wiki-operating_system');
    expect(parsed.source).toBe('wikipedia');
    expect(parsed.title).toBe('Operating System');
    expect(parsed.metadata.totalSectionsIncluded).toBe(5);
  });
});
