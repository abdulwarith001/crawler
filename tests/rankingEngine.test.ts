import { describe, it, expect } from 'vitest';
import { RankingEngine } from '../src/ranking/rankingEngine.js';
import { SearchResult } from '../src/types/search.js';

describe('RankingEngine', () => {
  const ranker = new RankingEngine();

  it('should rank search results descending by similarity score', () => {
    const results: SearchResult[] = [
      { id: 'doc-1', score: 0.65, text: 'Low score', metadata: {} },
      { id: 'doc-2', score: 0.98, text: 'Highest score', metadata: {} },
      { id: 'doc-3', score: 0.85, text: 'Medium score', metadata: {} },
    ];

    const ranked = ranker.rank(results, 10);

    expect(ranked.length).toBe(3);
    expect(ranked[0].id).toBe('doc-2'); // 0.98
    expect(ranked[1].id).toBe('doc-3'); // 0.85
    expect(ranked[2].id).toBe('doc-1'); // 0.65
  });

  it('should limit output to Top K results', () => {
    const results: SearchResult[] = [
      { id: 'doc-1', score: 0.90, text: 'Doc 1', metadata: {} },
      { id: 'doc-2', score: 0.80, text: 'Doc 2', metadata: {} },
      { id: 'doc-3', score: 0.70, text: 'Doc 3', metadata: {} },
    ];

    const ranked = ranker.rank(results, 2);

    expect(ranked.length).toBe(2);
    expect(ranked[0].id).toBe('doc-1');
    expect(ranked[1].id).toBe('doc-2');
  });

  it('should handle empty results array safely', () => {
    expect(ranker.rank([], 5)).toEqual([]);
  });
});
