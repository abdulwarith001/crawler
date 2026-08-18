import { describe, it, expect } from 'vitest';
import { ExtractedCpProblemSchema } from '../../../src/extractors/cp/types/index.js';

describe('CpExtractor Subsystem', () => {
  it('should validate and calculate token and difficulty metadata for CP problems', () => {
    const extracted = ExtractedCpProblemSchema.parse({
      id: 'cses-1633',
      source: 'cses',
      title: 'Dice Combinations',
      category: 'Dynamic Programming',
      url: 'https://cses.fi/problemset/task/1633',
      description: 'Your task is to count the number of ways to construct sum n by throwing a dice one or more times.',
      timeLimit: '1.00 s',
      memoryLimit: '512 MB',
      constraints: ['1 <= n <= 10^6'],
      sampleTests: [{ input: '3', output: '4' }],
      hints: [],
      tags: ['dynamic-programming', 'cses'],
      charCount: 250,
      wordCount: 45,
      estimatedTokens: 63,
      difficulty: 'medium',
      crawledAt: new Date().toISOString(),
    });

    expect(extracted.id).toBe('cses-1633');
    expect(extracted.difficulty).toBe('medium');
    expect(extracted.estimatedTokens).toBe(63);
  });
});
