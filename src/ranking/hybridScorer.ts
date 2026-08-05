import { RankingSignal } from './rankingSignal.js';
import { CosineSimilaritySignal } from './cosineSimilaritySignal.js';
import { TitleMatchSignal } from './titleMatchSignal.js';
import { TagMatchSignal } from './tagMatchSignal.js';
import { VectorItem } from '../types/search.js';

export interface HybridScorerOptions {
  signals?: RankingSignal[];
}

/**
 * HybridScorer responsibility:
 * Combines multiple ranking signals (70% Cosine Similarity + 20% Title Match + 10% Tag Match) into a unified relevance score.
 */
export class HybridScorer {
  private signals: RankingSignal[];

  constructor(options: HybridScorerOptions = {}) {
    this.signals = options.signals ?? [
      new CosineSimilaritySignal(0.70),
      new TitleMatchSignal(0.20),
      new TagMatchSignal(0.10),
    ];
  }

  calculateHybridScore(queryText: string, item: VectorItem, cosineScore: number): number {
    if (!this.signals || this.signals.length === 0) {
      return cosineScore;
    }

    let finalScore = 0;
    let totalWeight = 0;

    for (const signal of this.signals) {
      const signalScore = signal.score(queryText, item, cosineScore);
      finalScore += signalScore * signal.weight;
      totalWeight += signal.weight;
    }

    if (totalWeight <= 0) return cosineScore;

    const normalized = finalScore / totalWeight;
    return Math.max(0, Math.min(1.0, normalized));
  }
}
