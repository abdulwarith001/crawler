import { describe, it, expect } from 'vitest';
import { CpConfigLoader } from '../../../src/plugins/cp/config/cpConfigLoader.js';
import { RawCpProblemSchema } from '../../../src/plugins/cp/types/index.js';

describe('CpCollector Subsystem', () => {
  const loader = new CpConfigLoader();

  it('should load default CP configuration correctly', () => {
    const config = loader.load();
    expect(config.sources).toContain('cses');
    expect(config.sources).toContain('cp-algorithms');
    expect(config.sources).toContain('project-euler');
    expect(config.targetTokens).toBe(200000000);
    expect(config.concurrency).toBe(8);
  });

  it('should validate valid raw CP problem schema', () => {
    const rawProblem = {
      id: 'cses-1068',
      source: 'cses',
      title: 'Weird Algorithm',
      category: 'Introductory Problems',
      url: 'https://cses.fi/problemset/task/1068',
      description: 'Consider an algorithm that takes as input a positive integer n...',
      timeLimit: '1.00 s',
      memoryLimit: '512 MB',
      constraints: ['1 <= n <= 10^6'],
      sampleTests: [{ input: '3', output: '3 10 5 16 8 4 2 1' }],
      hints: [],
      tags: ['introductory-problems', 'cses'],
      crawledAt: new Date().toISOString(),
    };

    const validated = RawCpProblemSchema.parse(rawProblem);
    expect(validated.id).toBe('cses-1068');
    expect(validated.title).toBe('Weird Algorithm');
    expect(validated.sampleTests).toHaveLength(1);
  });
});
