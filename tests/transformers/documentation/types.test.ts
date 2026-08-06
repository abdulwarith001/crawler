import { describe, it, expect } from 'vitest';
import { TransformedDocDocSchema } from '../../../src/transformers/documentation/types/index.js';

describe('Documentation Transformer Domain Types & Zod Schemas', () => {
  it('should validate complete TransformedDocDoc schema payload', () => {
    const docData = {
      id: 'doc-expressjs-app-use',
      source: 'documentation' as const,
      title: 'app.use()',
      url: 'https://expressjs.com/en/4x/api.html#app.use',
      text: 'Source:\nExpress Documentation\n\nTitle:\napp.use()',
      metadata: {
        transformedAt: '2026-08-06T15:15:00.000Z',
        totalSectionsIncluded: 8,
        totalLines: 60,
        estimatedTokens: 250,
      },
    };

    const parsed = TransformedDocDocSchema.parse(docData);
    expect(parsed.id).toBe('doc-expressjs-app-use');
    expect(parsed.source).toBe('documentation');
    expect(parsed.title).toBe('app.use()');
    expect(parsed.metadata.totalSectionsIncluded).toBe(8);
  });
});
