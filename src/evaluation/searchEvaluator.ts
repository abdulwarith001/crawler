import { VectorSearchEngine } from '../engine/vectorSearchEngine.js';
import { EmbeddingProvider } from '../types/embedding.js';

export interface BenchmarkTestCase {
  query: string;
  expected: string; // Title, slug, or parent_id substring expected in results
}

export interface EvaluationReport {
  totalQueries: number;
  top1Accuracy: number; // % match in rank 1
  top3Accuracy: number; // % match in top 3
  top5Accuracy: number; // % match in top 5
  averageScore: number;
}

/**
 * SearchEvaluator responsibility:
 * Runs benchmark ground-truth test queries against embedding datasets and calculates Top-1, Top-3, Top-5 accuracy metrics.
 */
export class SearchEvaluator {
  private engine: VectorSearchEngine;

  constructor(engine?: VectorSearchEngine) {
    this.engine = engine ?? new VectorSearchEngine();
  }

  async evaluate(
    datasetPath: string,
    testCases: BenchmarkTestCase[],
    provider: EmbeddingProvider
  ): Promise<EvaluationReport> {
    if (!testCases || testCases.length === 0) {
      return {
        totalQueries: 0,
        top1Accuracy: 0,
        top3Accuracy: 0,
        top5Accuracy: 0,
        averageScore: 0,
      };
    }

    let top1Hits = 0;
    let top3Hits = 0;
    let top5Hits = 0;
    let scoreSum = 0;

    for (const testCase of testCases) {
      const { results } = await this.engine.search({
        dataset: datasetPath,
        query: testCase.query,
        topK: 5,
        provider,
      });

      if (results.length > 0) {
        scoreSum += results[0].score;
      }

      const expectedLower = testCase.expected.toLowerCase();

      // Check top 1
      if (results.length > 0) {
        const top1Text = this.getMatchText(results[0]);
        if (top1Text.includes(expectedLower)) {
          top1Hits++;
        }
      }

      // Check top 3
      const top3 = results.slice(0, 3);
      if (top3.some((res) => this.getMatchText(res).includes(expectedLower))) {
        top3Hits++;
      }

      // Check top 5
      if (results.some((res) => this.getMatchText(res).includes(expectedLower))) {
        top5Hits++;
      }
    }

    const total = testCases.length;

    return {
      totalQueries: total,
      top1Accuracy: Number(((top1Hits / total) * 100).toFixed(1)),
      top3Accuracy: Number(((top3Hits / total) * 100).toFixed(1)),
      top5Accuracy: Number(((top5Hits / total) * 100).toFixed(1)),
      averageScore: Number((scoreSum / total).toFixed(3)),
    };
  }

  private getMatchText(res: any): string {
    const meta = res.metadata || {};
    return (
      `${meta.title || ''} ${meta.parent_id || ''} ${meta.url || ''} ${res.text || ''}`.toLowerCase()
    );
  }
}
