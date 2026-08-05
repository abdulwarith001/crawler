import { describe, it, expect } from 'vitest';
import { HybridScorer } from '../src/ranking/hybridScorer.js';
import { TitleMatchSignal } from '../src/ranking/titleMatchSignal.js';
import { TagMatchSignal } from '../src/ranking/tagMatchSignal.js';
import { VectorItem } from '../src/types/search.js';

describe('Hybrid Ranking System', () => {
  it('TitleMatchSignal should give bonus score for exact title matches', () => {
    const signal = new TitleMatchSignal(0.20);
    const item: VectorItem = {
      id: 'doc-1',
      text: 'Proxy overview',
      embedding: [0.1],
      metadata: { title: 'Proxy() constructor' },
    };

    const score = signal.score('Proxy constructor', item, 0.8);
    expect(score).toBeGreaterThan(0.7);
  });

  it('TagMatchSignal should give bonus score for tag overlaps', () => {
    const signal = new TagMatchSignal(0.10);
    const item: VectorItem = {
      id: 'doc-1',
      text: 'Proxy overview',
      embedding: [0.1],
      metadata: { tags: ['javascript', 'proxy', 'web'] },
    };

    const score = signal.score('how to create proxy in javascript', item, 0.8);
    expect(score).toBeGreaterThan(0.4);
  });


  it('HybridScorer should combine signals into a weighted final score', () => {
    const scorer = new HybridScorer();
    const item: VectorItem = {
      id: 'doc-1',
      text: 'Proxy overview',
      embedding: [0.1],
      metadata: { title: 'Proxy', tags: ['proxy', 'javascript'] },
    };

    const score = scorer.calculateHybridScore('Proxy', item, 0.90);
    expect(score).toBeGreaterThan(0.85);
  });
});
