import pLimit from 'p-limit';
import { WikiConfigLoader } from './config/wikiConfigLoader.js';
import { WikiCrawlConfig, WikiCrawlConfigInput } from './config/wikiConfig.js';
import { WikiUrlNormalizer } from './filters/wikiUrlNormalizer.js';
import { WikipediaRelevanceFilter } from './filters/wikipediaRelevanceFilter.js';
import { WikiRejectionReporter } from './storage/wikiRejectionReporter.js';
import { WikiFetcher } from './fetcher/wikiFetcher.js';
import { IWikiFetcher } from './fetcher/wikiFetcherInterface.js';
import { BfsWikiQueue } from './queue/bfsWikiQueue.js';
import { IWikiQueue } from './queue/queueInterface.js';
import { WikiStorage } from './storage/wikiStorage.js';
import { QueueItem, RawWikiDataset, WikiArticle } from './types/index.js';

export type WikiProgressCallback = (message: string) => void;

/**
 * WikipediaCollector Master Orchestrator:
 * Coordinates BFS crawling across Wikipedia article trees starting from seed topics.
 * Enforces pre-queue relevance filtering, depth-aware thresholds, global URL deduplication,
 * per-seed maxPage bounds, resumable queue checkpointing, and structured rejection logging.
 */
export class WikipediaCollector {
  private readonly configLoader: WikiConfigLoader;
  private readonly urlNormalizer: WikiUrlNormalizer;
  private readonly relevanceFilter: WikipediaRelevanceFilter;
  private readonly rejectionReporter: WikiRejectionReporter;
  private readonly globalVisitedSet = new Set<string>();
  private readonly articleDiscoveryMap = new Map<string, Set<string>>();

  constructor(
    private readonly customFetcher?: IWikiFetcher,
    private readonly customQueue?: IWikiQueue,
    private readonly customStorage?: WikiStorage,
    customRelevanceFilter?: WikipediaRelevanceFilter
  ) {
    this.configLoader = new WikiConfigLoader();
    this.urlNormalizer = new WikiUrlNormalizer();
    this.relevanceFilter = customRelevanceFilter || new WikipediaRelevanceFilter();
    this.rejectionReporter = new WikiRejectionReporter();
  }

  /**
   * Resets global deduplication tracking state.
   */
  public resetGlobalVisited(): void {
    this.globalVisitedSet.clear();
    this.articleDiscoveryMap.clear();
  }

  /**
   * Returns list of seeds that discovered a given article URL.
   */
  public getSeedsForUrl(url: string): string[] {
    const norm = (this.urlNormalizer.normalize(url) || url).toLowerCase();
    const seedSet = this.articleDiscoveryMap.get(norm);
    return seedSet ? Array.from(seedSet) : [];
  }

  /**
   * Runs the BFS crawl pipeline across Wikipedia articles for each seed topic.
   *
   * @param input Seed string array or partial WikiCrawlConfigInput
   * @param onProgress Logging callback
   * @returns Array of collected RawWikiDataset objects
   */
  public async collect(
    input: WikiCrawlConfigInput,
    onProgress?: WikiProgressCallback
  ): Promise<RawWikiDataset[]> {
    const config = this.configLoader.load(input);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log('Starting Wikipedia Collector\n');

    const datasets: RawWikiDataset[] = [];

    for (const seedTopic of config.seeds) {
      log(`Seed:\n${seedTopic}\n`);

      const storage = this.customStorage || new WikiStorage(config);
      const queue = this.customQueue || new BfsWikiQueue(config);
      const fetcher = this.customFetcher || new WikiFetcher(config);

      const seedSlug = storage.getSeedSlug(seedTopic);

      if (config.fresh) {
        await queue.clearCheckpoint(seedSlug);
      }

      // Check for existing queue checkpoint for resume support
      const restored = !config.fresh && (await queue.loadCheckpoint(seedSlug));
      if (!restored) {
        const seedUrl = this.urlNormalizer.normalize(seedTopic);
        if (seedUrl) {
          const normKey = seedUrl.toLowerCase();
          let seedSet = this.articleDiscoveryMap.get(normKey);
          if (!seedSet) {
            seedSet = new Set<string>();
            this.articleDiscoveryMap.set(normKey, seedSet);
          }
          seedSet.add(seedTopic);

          queue.enqueue({
            url: seedUrl,
            depth: 0,
            parentUrl: null,
            score: 100,
            discoveredBySeeds: Array.from(seedSet),
          });
        }
      }

      const collectedArticles: WikiArticle[] = [];
      const workerLimit = pLimit(config.concurrency);
      let lastCheckpointCount = 0;

      // Register SIGINT / SIGTERM handler for Ctrl+C checkpointing
      let isInterrupted = false;
      const sigintHandler = async () => {
        if (isInterrupted) return;
        isInterrupted = true;
        log('\n  ⚠️ [Ctrl+C Interrupted] Saving queue checkpoint to disk before exiting...');
        await queue.saveCheckpoint(seedSlug);
        await this.rejectionReporter.close();
        log(`  💾 [Checkpoint Saved] Saved ${queue.size()} queued items and ${queue.getVisitedCount()} visited URLs to cache.`);
        process.exit(0);
      };

      process.on('SIGINT', sigintHandler);
      process.on('SIGTERM', sigintHandler);

      try {
        while (queue.size() > 0 && collectedArticles.length < config.maxPages) {
          const batchItems: QueueItem[] = [];
          while (
            queue.size() > 0 &&
            batchItems.length < config.concurrency &&
            collectedArticles.length + batchItems.length < config.maxPages
          ) {
            const item = queue.dequeue();
            if (!item) continue;

            const normUrl = (this.urlNormalizer.normalize(item.url) || item.url).toLowerCase();

            // Global URL Deduplication Check across all seeds
            if (this.globalVisitedSet.has(normUrl) || queue.isVisited(item.url)) {
              continue;
            }

            this.globalVisitedSet.add(normUrl);
            queue.markVisited(item.url);
            batchItems.push(item);
          }

          if (batchItems.length === 0) break;

          const batchArticles: WikiArticle[] = [];

          const batchPromises = batchItems.map((item) =>
            workerLimit(async () => {
              const article = await fetcher.fetchArticle(item.url, item.depth);
              if (article) {
                batchArticles.push(article);
                collectedArticles.push(article);
                log(
                  `  [Article ${collectedArticles.length}/${config.maxPages} | Depth ${item.depth}] ${article.title} (Queued: ${queue.size()})`
                );

                // Pre-Queue Relevance Filtering for child links
                for (const childUrl of article.links) {
                  const canonicalChildUrl = this.urlNormalizer.normalize(childUrl) || childUrl;
                  const normChildKey = canonicalChildUrl.toLowerCase();

                  // Record seed discovery metadata
                  let seedSet = this.articleDiscoveryMap.get(normChildKey);
                  if (!seedSet) {
                    seedSet = new Set<string>();
                    this.articleDiscoveryMap.set(normChildKey, seedSet);
                  }
                  seedSet.add(seedTopic);

                  // Skip if already visited globally
                  if (this.globalVisitedSet.has(normChildKey) || queue.isVisited(canonicalChildUrl)) {
                    continue;
                  }

                  const evalResult = this.relevanceFilter.evaluate({
                    candidateUrl: canonicalChildUrl,
                    depth: item.depth + 1,
                    seedTopic,
                    parentUrl: article.url,
                    parentTitle: article.title,
                    parentScore: item.score || 100,
                  });

                  if (evalResult.allowed) {
                    queue.enqueue({
                      url: evalResult.candidateUrl,
                      depth: item.depth + 1,
                      parentUrl: article.url,
                      score: evalResult.score,
                      discoveredBySeeds: Array.from(seedSet),
                    });
                  } else {
                    await this.rejectionReporter.logRejection(evalResult);
                  }
                }
              }
            })
          );

          await Promise.all(batchPromises);

          if (batchArticles.length > 0) {
            await storage.appendArticles(seedSlug, batchArticles);
          }

          // Save progress checkpoint after every batch iteration
          if (collectedArticles.length - lastCheckpointCount >= 50 || queue.size() === 0) {
            await queue.saveCheckpoint(seedSlug);
            lastCheckpointCount = collectedArticles.length;
          }

          // Rate limiting delay
          if (config.requestDelayMs > 0 && queue.size() > 0) {
            await new Promise((res) => setTimeout(res, config.requestDelayMs));
          }
        }
      } catch (err: any) {
        log(`⚠️ Notice: Seed topic "${seedTopic}" collection stopped (${err.message || String(err)}).`);
      } finally {
        process.removeListener('SIGINT', sigintHandler);
        process.removeListener('SIGTERM', sigintHandler);
      }

      const canonicalSeedUrl = this.urlNormalizer.normalize(seedTopic) || seedTopic;

      if (collectedArticles.length > 0) {
        // Finalize wiki dataset output file from streamed articles
        const savedFilePath = await storage.saveStreamedDataset(
          seedTopic,
          canonicalSeedUrl,
          config.maxDepth,
          collectedArticles
        );

        // Clear checkpoint on completion
        await queue.clearCheckpoint(seedSlug);

        const dataset: RawWikiDataset = {
          seed: seedTopic,
          seedUrl: canonicalSeedUrl,
          totalArticles: collectedArticles.length,
          collectedAt: new Date().toISOString(),
          articles: collectedArticles,
        };

        datasets.push(dataset);

        log(`Visited:\n${collectedArticles.length} articles\n`);
        log(`Queued:\n${queue.size()} links\n`);
        log(`Saved:\n${savedFilePath}\n`);
      }
    }

    await this.rejectionReporter.close();
    return datasets;
  }
}
