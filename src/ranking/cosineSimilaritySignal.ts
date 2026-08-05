import { RankingSignal } from './rankingSignal.js';
import { VectorItem } from '../types/search.js';

/**
 * CosineSimilaritySignal responsibility:
 * Wraps the vector cosine similarity score into a weighted ranking signal (default weight: 0.70).
 */
export class CosineSimilaritySignal implements RankingSignal {
  readonly name = 'CosineSimilaritySignal';
  readonly weight: number;

  constructor(weight: number = 0.70) {
    this.weight = weight;
  }

  score(queryText: string, item: VectorItem, cosineScore: number): number {
    // Cosine similarity ranges from -1.0 to +1.0, normalize to [0.0, 1.0] range
    return Math.max(0, cosineScore);
  }
}
