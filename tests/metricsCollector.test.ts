import { describe, it, expect } from 'vitest';
import { MetricsCollector } from '../src/metrics/metricsCollector.js';
import { SearchResult } from '../src/types/search.js';

describe('MetricsCollector', () => {
  it('should calculate accurate search metrics, top score, and average score', () => {
    const collector = new MetricsCollector();

    collector.startOverallTimer();
    collector.startEmbeddingTimer();
    collector.endEmbeddingTimer();
    collector.startSimilarityTimer();
    collector.endSimilarityTimer();
    collector.startRankingTimer();
    collector.endRankingTimer();

    const sampleResults: SearchResult[] = [
      { id: 'res-1', score: 0.90, text: 'Res 1', metadata: {} },
      { id: 'res-2', score: 0.70, text: 'Res 2', metadata: {} },
    ];

    const metrics = collector.calculateMetrics(100, sampleResults);

    expect(metrics.vectorsSearched).toBe(100);
    expect(metrics.topScore).toBe(0.9);
    expect(metrics.averageScore).toBe(0.8);
    expect(metrics.totalTimeMs).toBeGreaterThanOrEqual(0);
  });
});
