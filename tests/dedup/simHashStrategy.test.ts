import { describe, it, expect } from 'vitest';
import { SimHashStrategy } from '../../src/dedup/strategies/simHashStrategy.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('SimHashStrategy Subsystem', () => {
  const strategy = new SimHashStrategy(6, 5);

  const docOriginal: CorpusDocument = {
    id: 'doc-orig',
    source: 'wikipedia',
    plugin: 'wikipedia',
    text: 'Artificial intelligence is intelligence demonstrated by machines, as opposed to intelligence displayed by animals including humans. AI research has been defined as the field of study of intelligent agents.',
    metadata: {},
  };

  const docMinorEdit: CorpusDocument = {
    id: 'doc-edit',
    source: 'wikipedia',
    plugin: 'wikipedia',
    text: 'Artificial intelligence is intelligence demonstrated by computers, as opposed to intelligence displayed by animals including humans. AI research has been defined as the study of intelligent agents.',
    metadata: {},
  };

  const docCompletelyDifferent: CorpusDocument = {
    id: 'doc-diff',
    source: 'wikipedia',
    plugin: 'wikipedia',
    text: 'Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy that can later be released to fuel the organisms activities.',
    metadata: {},
  };

  it('should compute non-zero 64-bit SimHash fingerprint', () => {
    const fp = strategy.computeSimHash('Hello world this is a test for simhash fingerprint generation');
    expect(fp).not.toBe(0n);
  });

  it('should detect near-duplicate documents with minor text variations', () => {
    strategy.clear();
    const res1 = strategy.checkAndIndex(docOriginal);
    expect(res1.isDuplicate).toBe(false);

    const res2 = strategy.checkAndIndex(docMinorEdit);
    expect(res2.isDuplicate).toBe(true);
    expect(res2.strategyName).toBe('SimHashStrategy');
    expect(res2.duplicateOfId).toBe('doc-orig');
  });

  it('should allow completely different documents to pass as unique', () => {
    strategy.clear();
    strategy.checkAndIndex(docOriginal);

    const resDiff = strategy.checkAndIndex(docCompletelyDifferent);
    expect(resDiff.isDuplicate).toBe(false);
  });
});
