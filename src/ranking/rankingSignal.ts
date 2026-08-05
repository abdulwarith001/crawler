import { VectorItem } from '../types/search.js';

/**
 * RankingSignal interface responsibility:
 * Defines a weighted scoring signal contract for hybrid ranking (e.g. Cosine Similarity, Title Match, Tag Match).
 */
export interface RankingSignal {
  readonly name: string;
  readonly weight: number; // Relative weight (e.g. 0.70 for 70%)
  score(queryText: string, item: VectorItem, cosineScore: number): number;
}
