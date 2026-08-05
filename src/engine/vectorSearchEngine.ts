import {
  VectorSearchOptions,
  SearchResult,
  SearchStats,
  VectorItem,
  Similarity,
  Ranker,
  MetadataFilter,
} from '../types/search.js';
import { CosineSimilarity } from '../similarity/cosineSimilarity.js';
import { RankingEngine } from '../ranking/rankingEngine.js';
import { SimpleMetadataFilter } from '../filters/simpleMetadataFilter.js';
import { EmbeddingReader } from '../storage/embeddingReader.js';
import { MetricsCollector, SearchMetrics } from '../metrics/metricsCollector.js';
import { HybridScorer } from '../ranking/hybridScorer.js';
import { QueryCache } from '../cache/queryCache.js';

export interface VectorSearchEngineOptions {
  similarity?: Similarity;
  ranker?: Ranker;
  filter?: MetadataFilter;
  reader?: EmbeddingReader;
  hybridScorer?: HybridScorer;
  queryCache?: QueryCache;
}

/**
 * VectorSearchEngine responsibility:
 * Orchestrates offline vector search, query embedding generation with SHA-256 caching, hybrid similarity scoring, metadata filtering, and result ranking.
 */
export class VectorSearchEngine {
  private similarity: Similarity;
  private ranker: Ranker;
  private filter: MetadataFilter;
  private reader: EmbeddingReader;
  private hybridScorer: HybridScorer;
  private queryCache: QueryCache;

  constructor(options: VectorSearchEngineOptions = {}) {
    this.similarity = options.similarity ?? new CosineSimilarity();
    this.ranker = options.ranker ?? new RankingEngine();
    this.filter = options.filter ?? new SimpleMetadataFilter();
    this.reader = options.reader ?? new EmbeddingReader();
    this.hybridScorer = options.hybridScorer ?? new HybridScorer();
    this.queryCache = options.queryCache ?? new QueryCache();
  }

  async search(options: VectorSearchOptions): Promise<{ results: SearchResult[]; stats: SearchStats; metrics: SearchMetrics }> {
    const metricsCollector = new MetricsCollector();
    metricsCollector.startOverallTimer();

    const topK = options.topK ?? 5;

    console.log('\n==================================================');
    console.log('🔍 RUNNING VECTOR SEARCH ENGINE');
    console.log(`Dataset Path : ${options.dataset}`);
    console.log(`Query Text   : "${options.query}"`);
    console.log(`Top K        : ${topK}`);
    console.log('==================================================\n');

    // 1. Load Vector Embeddings Dataset from Disk
    console.log(`Loading embeddings from ${options.dataset}...`);
    const vectorItems = await this.reader.read<VectorItem>(options.dataset);
    console.log(`Loaded ${vectorItems.length} vector embeddings.`);

    // 2. Load Query Cache & Generate/Fetch Embedding Vector
    metricsCollector.startEmbeddingTimer();
    await this.queryCache.load();
    let queryEmbedding = this.queryCache.get(options.query);

    if (queryEmbedding) {
      console.log(`⚡ CACHE HIT: Reused cached query vector embedding.`);
      metricsCollector.endEmbeddingTimer();
    } else {
      console.log(`Generating query embedding via provider...`);
      queryEmbedding = await options.provider.embed(options.query);
      metricsCollector.endEmbeddingTimer();

      this.queryCache.set(options.query, queryEmbedding);
      await this.queryCache.save();
    }

    console.log(`Query vector generated (${queryEmbedding.length} dimensions).`);

    // 3. Brute-Force Similarity Calculation, Hybrid Scoring & Metadata Filtering
    console.log(`Computing ${this.similarity.name} & Hybrid Scoring...`);
    metricsCollector.startSimilarityTimer();
    const scoredResults: SearchResult[] = [];
    let scoredCount = 0;

    for (let i = 0; i < vectorItems.length; i++) {
      const item = vectorItems[i];

      // Malformed record check
      if (!item || !Array.isArray(item.embedding) || item.embedding.length === 0) {
        console.warn(`⚠️ Skipping malformed vector record at index ${i} (missing embedding array).`);
        continue;
      }

      // Metadata Filter check
      if (options.filter && !this.filter.filter(item, options.filter)) {
        continue; // Skip item not matching metadata filter
      }

      try {
        const rawCosineScore = this.similarity.score(queryEmbedding, item.embedding);
        const hybridScore = this.hybridScorer.calculateHybridScore(options.query, item, rawCosineScore);

        scoredCount++;
        scoredResults.push({
          id: item.id || `vec-${i}`,
          score: hybridScore,
          text: item.text || '',
          metadata: item.metadata || {},
        });
      } catch (err: any) {
        console.warn(`⚠️ Skipping vector comparison at index ${i}: ${err.message}`);
      }
    }

    metricsCollector.endSimilarityTimer();
    console.log(`Compared and scored ${scoredCount} vectors.`);

    // 4. Rank Results & Slice Top K
    console.log(`Ranking results using ${this.ranker.name}...`);
    metricsCollector.startRankingTimer();
    const topResults = this.ranker.rank(scoredResults, topK);
    metricsCollector.endRankingTimer();

    const metrics = metricsCollector.calculateMetrics(vectorItems.length, topResults);

    console.log(metricsCollector.formatMetricsReport(metrics));

    return {
      results: topResults,
      stats: {
        totalVectorsLoaded: vectorItems.length,
        totalScored: scoredCount,
        searchTimeMs: metrics.totalTimeMs,
        topKReturned: topResults.length,
      },
      metrics,
    };
  }
}
