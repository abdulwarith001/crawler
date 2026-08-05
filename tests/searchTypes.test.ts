import { describe, it, expect } from 'vitest';
import type { VectorItem, SearchResult, Similarity, Ranker } from '../src/types/search.js';

describe('Vector Search Engine Domain Contracts', () => {
  it('should construct a valid VectorItem object', () => {
    const item: VectorItem = {
      id: 'article-001-1',
      text: 'React useEffect Hook syncs component state.',
      embedding: [0.1, -0.2, 0.3],
      metadata: { title: 'useEffect Guide', tags: ['react'] },
    };

    expect(item.id).toBe('article-001-1');
    expect(item.embedding.length).toBe(3);
    expect(item.metadata.title).toBe('useEffect Guide');
  });

  it('should construct a valid SearchResult object', () => {
    const result: SearchResult = {
      id: 'article-001-1',
      score: 0.942,
      text: 'React useEffect Hook syncs component state.',
      metadata: { title: 'useEffect Guide' },
    };

    expect(result.score).toBe(0.942);
    expect(result.id).toBe('article-001-1');
  });

  it('should satisfy Similarity strategy interface contract', () => {
    const mockSimilarity: Similarity = {
      name: 'MockSimilarity',
      score(a, b) {
        return 1.0;
      },
    };

    expect(mockSimilarity.name).toBe('MockSimilarity');
    expect(mockSimilarity.score([1], [1])).toBe(1.0);
  });

  it('should satisfy Ranker strategy interface contract', () => {
    const mockRanker: Ranker = {
      name: 'MockRanker',
      rank(results) {
        return results;
      },
    };

    expect(mockRanker.name).toBe('MockRanker');
  });
});
