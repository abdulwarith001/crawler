import { SearchResult } from '../types/search.js';

export interface SearchMetrics {
  embeddingTimeMs: number;
  similarityTimeMs: number;
  rankingTimeMs: number;
  totalTimeMs: number;
  vectorsSearched: number;
  topScore: number;
  averageScore: number;
}

/**
 * MetricsCollector responsibility:
 * Records fine-grained timing checkpoints and calculates summary search metrics (top score, average score, latency).
 */
export class MetricsCollector {
  private startTime: number = 0;
  private embeddingStart: number = 0;
  private embeddingEnd: number = 0;
  private similarityStart: number = 0;
  private similarityEnd: number = 0;
  private rankingStart: number = 0;
  private rankingEnd: number = 0;

  startOverallTimer(): void {
    this.startTime = Date.now();
  }

  startEmbeddingTimer(): void {
    this.embeddingStart = Date.now();
  }

  endEmbeddingTimer(): void {
    this.embeddingEnd = Date.now();
  }

  startSimilarityTimer(): void {
    this.similarityStart = Date.now();
  }

  endSimilarityTimer(): void {
    this.similarityEnd = Date.now();
  }

  startRankingTimer(): void {
    this.rankingStart = Date.now();
  }

  endRankingTimer(): void {
    this.rankingEnd = Date.now();
  }

  calculateMetrics(vectorsSearched: number, results: SearchResult[]): SearchMetrics {
    const totalTimeMs = Date.now() - this.startTime;
    const embeddingTimeMs = this.embeddingEnd - this.embeddingStart;
    const similarityTimeMs = this.similarityEnd - this.similarityStart;
    const rankingTimeMs = this.rankingEnd - this.rankingStart;

    const topScore = results.length > 0 ? Number(results[0].score.toFixed(3)) : 0;

    let averageScore = 0;
    if (results.length > 0) {
      const sum = results.reduce((acc, res) => acc + res.score, 0);
      averageScore = Number((sum / results.length).toFixed(3));
    }

    return {
      embeddingTimeMs: Math.max(0, embeddingTimeMs),
      similarityTimeMs: Math.max(0, similarityTimeMs),
      rankingTimeMs: Math.max(0, rankingTimeMs),
      totalTimeMs: Math.max(0, totalTimeMs),
      vectorsSearched,
      topScore,
      averageScore,
    };
  }

  formatMetricsReport(metrics: SearchMetrics): string {
    return [
      '\n==================================================',
      '⚡ SEARCH PERFORMANCE METRICS',
      '==================================================',
      `Embedding Time : ${metrics.embeddingTimeMs} ms`,
      `Search Time    : ${metrics.similarityTimeMs} ms`,
      `Ranking Time   : ${metrics.rankingTimeMs} ms`,
      `Total Time     : ${metrics.totalTimeMs} ms`,
      `Vectors        : ${metrics.vectorsSearched}`,
      `Top Score      : ${metrics.topScore}`,
      `Average Score  : ${metrics.averageScore}`,
      '==================================================\n',
    ].join('\n');
  }
}
