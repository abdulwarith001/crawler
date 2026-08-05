import { RankingSignal } from './rankingSignal.js';
import { VectorItem } from '../types/search.js';

/**
 * TitleMatchSignal responsibility:
 * Evaluates lexical title overlap between query text and metadata.title (default weight: 0.20).
 */
export class TitleMatchSignal implements RankingSignal {
  readonly name = 'TitleMatchSignal';
  readonly weight: number;

  constructor(weight: number = 0.20) {
    this.weight = weight;
  }

  score(queryText: string, item: VectorItem, cosineScore: number): number {
    const title = (item.metadata?.title as string) || '';
    if (!title || !queryText) return 0;

    const lowerTitle = title.toLowerCase();
    const lowerQuery = queryText.toLowerCase();

    // Exact title match bonus
    if (lowerTitle === lowerQuery) return 1.0;
    if (lowerTitle.includes(lowerQuery) || lowerQuery.includes(lowerTitle)) return 0.8;

    // Word token overlap ratio
    const queryTokens = lowerQuery.split(/\s+/).filter((t) => t.length > 2);
    if (queryTokens.length === 0) return 0;

    const matchingTokens = queryTokens.filter((token) => lowerTitle.includes(token));
    return matchingTokens.length / queryTokens.length;
  }
}
