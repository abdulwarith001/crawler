import { Ranker, SearchResult } from '../types/search.js';
import { DocumentDeduplicator, Deduplicator } from '../deduplication/documentDeduplicator.js';

export interface RankingEngineOptions {
  deduplicator?: Deduplicator;
  deduplicate?: boolean;
}

/**
 * RankingEngine responsibility:
 * Ranks search results in descending order by similarity score, performs result diversification (parent document deduplication), and returns Top K matches.
 */
export class RankingEngine implements Ranker {
  readonly name = 'RankingEngine';
  private deduplicator: Deduplicator;
  private deduplicateEnabled: boolean;

  constructor(options: RankingEngineOptions = {}) {
    this.deduplicator = options.deduplicator ?? new DocumentDeduplicator();
    this.deduplicateEnabled = options.deduplicate ?? true;
  }

  rank(results: SearchResult[], topK: number = 5): SearchResult[] {
    if (!results || results.length === 0) {
      return [];
    }

    // 1. Sort all candidates descending by similarity score
    const sorted = [...results].sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.id.localeCompare(b.id);
    });

    // 2. Diversify results by deduplicating parent documents
    const diversified = this.deduplicateEnabled
      ? this.deduplicator.deduplicate(sorted)
      : sorted;

    // 3. Return Top K unique matches
    const limit = Math.max(1, topK);
    return diversified.slice(0, limit);
  }
}
