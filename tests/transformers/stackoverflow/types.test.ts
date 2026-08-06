import { describe, it, expect } from 'vitest';
import { TransformedStackDocSchema } from '../../../src/transformers/stackoverflow/types/index.js';

describe('Stack Overflow Transformer Domain Types & Zod Schemas', () => {
  it('should validate complete TransformedStackDoc schema payload', () => {
    const docData = {
      id: 'stack-1049800',
      source: 'stackoverflow' as const,
      questionId: 1049800,
      title: 'How do I debounce a function in JavaScript?',
      tags: ['javascript', 'debounce'],
      text: 'Question:\nHow do I debounce a function in JavaScript?\n\nAccepted Answer:\nHere is how.',
      metadata: {
        transformedAt: '2026-08-06T15:35:00.000Z',
        totalAnswersIncluded: 1,
        totalCodeBlocksIncluded: 1,
        totalLines: 20,
        estimatedTokens: 100,
      },
    };

    const parsed = TransformedStackDocSchema.parse(docData);
    expect(parsed.id).toBe('stack-1049800');
    expect(parsed.source).toBe('stackoverflow');
    expect(parsed.tags).toEqual(['javascript', 'debounce']);
    expect(parsed.metadata.totalAnswersIncluded).toBe(1);
  });
});
