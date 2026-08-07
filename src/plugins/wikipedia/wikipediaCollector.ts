import pLimit from 'p-limit';
import { WikiConfigLoader } from './config/wikiConfigLoader.js';
import { WikiCrawlConfig, WikiCrawlConfigInput } from './config/wikiConfig.js';
import { WikiUrlNormalizer } from './filters/wikiUrlNormalizer.js';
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
 * Enforces depth, max page bounds, worker concurrency, resumable queue checkpointing,
 * and outputs clean formatted logs matching exact specification requirements.
 */
export class WikipediaCollector {
  private readonly configLoader: WikiConfigLoader;
  private readonly urlNormalizer: WikiUrlNormalizer;

  constructor(
    private readonly customFetcher?: IWikiFetcher,
    private readonly customQueue?: IWikiQueue,
    private readonly customStorage?: WikiStorage
  ) {
    this.configLoader = new WikiConfigLoader();
    this.urlNormalizer = new WikiUrlNormalizer();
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
          queue.enqueue({
            url: seedUrl,
            depth: 0,
            parentUrl: null,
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
            if (item && !queue.isVisited(item.url)) {
              queue.markVisited(item.url);
              batchItems.push(item);
            }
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

                // Enqueue internal child links
                for (const childUrl of article.links) {
                  queue.enqueue({
                    url: childUrl,
                    depth: item.depth + 1,
                    parentUrl: article.url,
                  });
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

    return datasets;
  }
}
