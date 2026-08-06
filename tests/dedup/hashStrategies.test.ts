import { describe, it, expect } from 'vitest';
import { ExactHashStrategy } from '../../src/dedup/strategies/exactHashStrategy.js';
import { NormalizedHashStrategy } from '../../src/dedup/strategies/normalizedHashStrategy.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('Exact & Normalized Hash Deduplication Strategies', () => {
  const doc1: CorpusDocument = {
    id: 'doc-1',
    source: 'github',
    plugin: 'github',
    text: 'function add(a, b) {\n  return a + b;\n}',
    metadata: {},
  };

  const doc2Identical: CorpusDocument = {
    id: 'doc-2',
    source: 'github',
    plugin: 'github',
    text: 'function add(a, b) {\n  return a + b;\n}',
    metadata: {},
  };

  const doc3FormattingOnly: CorpusDocument = {
    id: 'doc-3',
    source: 'github',
    plugin: 'github',
    text: 'FUNCTION   add(a, b)  {\n\n   return a + b;   \n}',
    metadata: {},
  };

  it('ExactHashStrategy should detect 100% exact text duplicates', () => {
    const strategy = new ExactHashStrategy();
    const res1 = strategy.checkAndIndex(doc1);
    expect(res1.isDuplicate).toBe(false);

    const res2 = strategy.checkAndIndex(doc2Identical);
    expect(res2.isDuplicate).toBe(true);
    expect(res2.strategyName).toBe('ExactHashStrategy');
    expect(res2.duplicateOfId).toBe('doc-1');
  });

  it('NormalizedHashStrategy should detect formatting & casing duplicates', () => {
    const strategy = new NormalizedHashStrategy();
    const res1 = strategy.checkAndIndex(doc1);
    expect(res1.isDuplicate).toBe(false);

    const res3 = strategy.checkAndIndex(doc3FormattingOnly);
    expect(res3.isDuplicate).toBe(true);
    expect(res3.strategyName).toBe('NormalizedHashStrategy');
    expect(res3.duplicateOfId).toBe('doc-1');
  });
});
