import { describe, it, expect } from 'vitest';
import { MinHashLshStrategy } from '../../src/dedup/strategies/minHashLshStrategy.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('MinHashLshStrategy Subsystem', () => {
  const strategy = new MinHashLshStrategy(0.7, 64, 16, 3);

  const docOriginal: CorpusDocument = {
    id: 'doc-orig',
    source: 'stackoverflow',
    plugin: 'stackoverflow',
    text: 'How do I use React useEffect hook properly? The useEffect hook lets you perform side effects in function components including fetching data and subscribing to events.',
    metadata: {},
  };

  const docNearDuplicate: CorpusDocument = {
    id: 'doc-near',
    source: 'stackoverflow',
    plugin: 'stackoverflow',
    text: 'How do I use React useEffect hook properly? The useEffect hook lets you perform side effects in functional components including fetching data and subscribing to events.',
    metadata: {},
  };

  const docDifferent: CorpusDocument = {
    id: 'doc-diff',
    source: 'stackoverflow',
    plugin: 'stackoverflow',
    text: 'Docker containerization allows developers to package applications with all dependencies into standardized units for software development.',
    metadata: {},
  };

  it('should generate K=64 length MinHash signature vector', () => {
    const sig = strategy.computeMinHashSignature(docOriginal.text);
    expect(sig).toHaveLength(64);
  });

  it('should detect near-duplicate documents via LSH band buckets', () => {
    strategy.clear();
    const res1 = strategy.checkAndIndex(docOriginal);
    expect(res1.isDuplicate).toBe(false);

    const res2 = strategy.checkAndIndex(docNearDuplicate);
    expect(res2.isDuplicate).toBe(true);
    expect(res2.strategyName).toBe('MinHashLshStrategy');
    expect(res2.duplicateOfId).toBe('doc-orig');
    expect(res2.similarityScore).toBeGreaterThanOrEqual(0.7);
  });

  it('should allow distinct documents to pass as unique', () => {
    strategy.clear();
    strategy.checkAndIndex(docOriginal);

    const resDiff = strategy.checkAndIndex(docDifferent);
    expect(resDiff.isDuplicate).toBe(false);
  });
});
