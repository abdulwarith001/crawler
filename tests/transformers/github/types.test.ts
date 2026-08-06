import { describe, it, expect } from 'vitest';
import { TransformedDocumentSchema } from '../../../src/transformers/github/types/index.js';

describe('GitHub Transformer Domain Types & Zod Schemas', () => {
  it('should validate complete TransformedDocument schema payload', () => {
    const docData = {
      id: 'github-abdulwarith001-nova',
      source: 'github' as const,
      repository: 'abdulwarith001/nova',
      language: 'TypeScript',
      license: 'MIT',
      text: 'Repository:\nabdulwarith001/nova\n\nDescription:\nAI Engine',
      metadata: {
        transformedAt: '2026-08-06T15:00:00.000Z',
        totalFilesIncluded: 15,
        totalLines: 120,
        estimatedTokens: 350,
      },
    };

    const parsed = TransformedDocumentSchema.parse(docData);
    expect(parsed.id).toBe('github-abdulwarith001-nova');
    expect(parsed.source).toBe('github');
    expect(parsed.language).toBe('TypeScript');
    expect(parsed.metadata.totalFilesIncluded).toBe(15);
  });
});
