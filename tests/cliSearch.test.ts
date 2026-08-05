import { describe, it, expect, vi } from 'vitest';
import { parseCliArgs } from '../src/cli/args.js';

describe('CLI Vector Search Arguments Parser', () => {
  it('should parse --dataset, --query, and --top CLI flags correctly', () => {
    const originalArgv = process.argv;
    process.argv = [
      'node',
      'runSearch.js',
      '--dataset',
      'output/react.embeddings.json',
      '--query',
      'How do I use useEffect?',
      '--top',
      '5',
    ];

    const args = parseCliArgs();

    expect(args.dataset).toBe('output/react.embeddings.json');
    expect(args.query).toBe('How do I use useEffect?');
    expect(args.topK).toBe(5);

    process.argv = originalArgv;
  });
});
