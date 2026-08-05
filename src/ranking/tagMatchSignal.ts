import { RankingSignal } from './rankingSignal.js';
import { VectorItem } from '../types/search.js';

/**
 * TagMatchSignal responsibility:
 * Evaluates keyword overlap between query text and metadata.tags array (default weight: 0.10).
 */
export class TagMatchSignal implements RankingSignal {
  readonly name = 'TagMatchSignal';
  readonly weight: number;

  constructor(weight: number = 0.10) {
    this.weight = weight;
  }

  score(queryText: string, item: VectorItem, cosineScore: number): number {
    const tags = item.metadata?.tags;
    if (!tags || !Array.isArray(tags) || tags.length === 0 || !queryText) {
      return 0;
    }

    const lowerQuery = queryText.toLowerCase();
    const lowerTags = tags.map((t) => String(t).toLowerCase());

    const queryTokens = lowerQuery.split(/\s+/).filter((t) => t.length > 2);
    if (queryTokens.length === 0) return 0;

    const matchingTags = lowerTags.filter((tag) =>
      queryTokens.some((token) => tag.includes(token) || token.includes(tag))
    );

    return Math.min(1.0, matchingTags.length / Math.max(1, queryTokens.length));
  }
}
