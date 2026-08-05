import { describe, it, expect } from 'vitest';
import { DocumentDeduplicator } from '../src/deduplication/documentDeduplicator.js';
import { RankingEngine } from '../src/ranking/rankingEngine.js';
import { SearchResult } from '../src/types/search.js';

describe('DocumentDeduplicator & Result Diversification', () => {
  const deduplicator = new DocumentDeduplicator();

  it('should keep only the highest-scoring chunk for each unique parent document', () => {
    const rawResults: SearchResult[] = [
      {
        id: 'proxy-constructor-chunk-2',
        score: 0.95,
        text: 'Proxy constructor chunk 2 content',
        metadata: { parent_id: 'proxy-constructor-doc', title: 'Proxy() constructor' },
      },
      {
        id: 'proxy-overview-doc',
        score: 0.91,
        text: 'Proxy object overview',
        metadata: { parent_id: 'proxy-overview-doc', title: 'Proxy' },
      },
      {
        id: 'proxy-constructor-chunk-1',
        score: 0.88,
        text: 'Proxy constructor chunk 1 content',
        metadata: { parent_id: 'proxy-constructor-doc', title: 'Proxy() constructor' },
      },
    ];

    const deduplicated = deduplicator.deduplicate(rawResults);

    expect(deduplicated.length).toBe(2);
    expect(deduplicated[0].id).toBe('proxy-constructor-chunk-2'); // 0.95 (kept)
    expect(deduplicated[1].id).toBe('proxy-overview-doc'); // 0.91 (kept)
    // proxy-constructor-chunk-1 (0.88) was discarded as a duplicate parent_id
  });

  it('should fall back to metadata.url or metadata.slug if parent_id is missing', () => {
    const rawResults: SearchResult[] = [
      {
        id: 'page-chunk-1',
        score: 0.85,
        text: 'Chunk 1',
        metadata: { url: 'https://developer.mozilla.org/docs/array' },
      },
      {
        id: 'page-chunk-2',
        score: 0.80,
        text: 'Chunk 2',
        metadata: { url: 'https://developer.mozilla.org/docs/array' },
      },
    ];

    const deduplicated = deduplicator.deduplicate(rawResults);

    expect(deduplicated.length).toBe(1);
    expect(deduplicated[0].id).toBe('page-chunk-1');
  });

  it('should seamlessly integrate into RankingEngine', () => {
    const ranker = new RankingEngine();

    const rawResults: SearchResult[] = [
      {
        id: 'chunk-1',
        score: 0.99,
        text: 'Top chunk',
        metadata: { parent_id: 'doc-A' },
      },
      {
        id: 'chunk-2',
        score: 0.95,
        text: 'Second chunk of doc-A',
        metadata: { parent_id: 'doc-A' },
      },
      {
        id: 'chunk-3',
        score: 0.82,
        text: 'Top chunk of doc-B',
        metadata: { parent_id: 'doc-B' },
      },
    ];

    const ranked = ranker.rank(rawResults, 2);

    expect(ranked.length).toBe(2);
    expect(ranked[0].id).toBe('chunk-1'); // doc-A
    expect(ranked[1].id).toBe('chunk-3'); // doc-B
  });
});
