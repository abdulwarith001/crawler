import { CrawlConfigInput, CrawlConfigSchema, CrawlConfig, QueueItem, CrawledPage } from '../types/index.js';
import { IQueue, InMemoryQueue } from './queue.js';
import { DiskQueue } from './diskQueue.js';
import { IVisitedStore, HashedVisitedStore } from './visitedStore.js';
import { Scheduler } from './scheduler.js';
import { Worker } from './worker.js';
import { AxiosFetcher, IFetcher } from '../network/fetcher.js';
import { RateLimiter } from '../network/rateLimiter.js';
import { RobotsParser, IRobotsParser } from '../network/robots.js';
import { IStorage } from '../storage/storage.js';
import { JsonStorage } from '../storage/jsonStorage.js';
import { URLNormalizer } from '../parser/urlNormalizer.js';

export interface CrawlerDependencies {
  queue?: IQueue;
  visitedStore?: IVisitedStore;
  storage?: IStorage;
  fetcher?: IFetcher;
  rateLimiter?: RateLimiter;
  robotsParser?: IRobotsParser;
  scheduler?: Scheduler;
}

/**
 * WebCrawler Engine (Coordinator)
 *
 * Responsibilities:
 * - Validate crawl configuration using Zod.
 * - Orchestrate queue, scheduler, workers, rate limiting, and storage components.
 * - Enforce BFS depth limits, max page limits, and domain scoping.
 * - Provide real-time structured logging.
 */
export class WebCrawler {
  private config: CrawlConfig;
  private queue: IQueue;
  private visited: IVisitedStore;
  private storage: IStorage;
  private fetcher: IFetcher;
  private rateLimiter: RateLimiter;
  private robotsParser: IRobotsParser | null = null;
  private scheduler: Scheduler;
  private worker: Worker;

  private processedPagesCount = 0;
  private seedDomains = new Set<string>();
  private seedPrefixes: string[] = [];

  constructor(configInput: CrawlConfigInput, customDeps: CrawlerDependencies = {}) {
    this.config = CrawlConfigSchema.parse(configInput);

    this.queue = customDeps.queue ?? new DiskQueue();
    this.visited = customDeps.visitedStore ?? new HashedVisitedStore({ enableDiskLogging: true });
    this.storage = customDeps.storage ?? new JsonStorage({
      outputPath: this.config.outputFile,
      saveHtml: this.config.saveHtml,
    });
    this.fetcher = customDeps.fetcher ?? new AxiosFetcher({ timeout: 10000 });
    this.rateLimiter = customDeps.rateLimiter ?? new RateLimiter(this.config.requestDelay);

    if (this.config.respectRobotsTxt) {
      this.robotsParser = customDeps.robotsParser ?? new RobotsParser(this.fetcher);
    }

    this.scheduler = customDeps.scheduler ?? new Scheduler({ concurrency: this.config.concurrency });

    this.worker = new Worker({
      fetcher: this.fetcher,
      rateLimiter: this.rateLimiter,
      robotsParser: this.robotsParser,
      storage: this.storage,
      respectRobotsTxt: this.config.respectRobotsTxt,
    });
  }

  /**
   * Executes the web crawl process according to the configured parameters.
   */
  async crawl(): Promise<CrawledPage[]> {
    console.log('==================================================');
    console.log('🚀 STARTING CRAWL SESSION');
    console.log(`Seed URLs: ${this.config.seedUrls.join(', ')}`);
    console.log(`Max Depth: ${this.config.maxDepth} | Max Pages: ${this.config.maxPages} | Concurrency: ${this.config.concurrency}`);
    console.log('==================================================\n');

    // 1. Enqueue seed URLs
    for (const rawSeed of this.config.seedUrls) {
      const normalizedSeed = URLNormalizer.normalize(rawSeed);
      if (normalizedSeed && !this.visited.has(normalizedSeed)) {
        try {
          const u = new URL(normalizedSeed);
          this.seedDomains.add(u.hostname.toLowerCase());
          this.seedPrefixes.push(u.origin + u.pathname);
        } catch {
          // invalid seed URL format
        }

        this.visited.add(normalizedSeed);
        this.queue.enqueue({ url: normalizedSeed, depth: 0, parent: null });
      }
    }

    // 2. Main Crawl Loop
    while (!this.queue.isEmpty()) {
      // Check if max pages limit reached
      if (this.processedPagesCount >= this.config.maxPages) {
        console.log(`\n🛑 REACHED MAX PAGES LIMIT (${this.config.maxPages}). Stopping crawl.`);
        this.queue.clear();
        break;
      }

      // Dequeue a batch of up to concurrency items
      const batch: QueueItem[] = [];
      while (!this.queue.isEmpty() && batch.length < this.config.concurrency) {
        const item = this.queue.dequeue();
        if (item) batch.push(item);
      }

      if (batch.length === 0) break;

      // Execute batch concurrently using Promise.allSettled
      const results = await Promise.allSettled(
        batch.map((item) => this.processQueueItem(item))
      );

      // Handle any unexpected worker errors safely
      for (let i = 0; i < results.length; i++) {
        const res = results[i];
        if (res.status === 'rejected') {
          console.error(`⚠️ Request failed for ${batch[i].url}:`, res.reason);
        }
      }
    }

    // 3. Finalize Storage Output
    await this.storage.finish();

    console.log('\n==================================================');
    console.log(`✅ CRAWL COMPLETE`);
    console.log(`Total Pages Visited: ${this.processedPagesCount}`);
    console.log(`Unique URLs Discovered: ${this.visited.size()}`);
    if (this.storage instanceof JsonStorage) {
      console.log(`Saved output file: ${this.storage.getOutputPath()}`);
    }
    console.log('==================================================');

    return (this.storage instanceof JsonStorage) ? this.storage.getPages() : [];
  }

  private async processQueueItem(item: QueueItem): Promise<void> {
    if (this.processedPagesCount >= this.config.maxPages) {
      return;
    }

    console.log(`--------------------------------------------------`);
    console.log(`QUEUE SIZE: ${this.queue.size()}`);
    console.log(`VISITING  : ${item.url} (Depth: ${item.depth})`);

    const result = await this.scheduler.schedule(() => this.worker.processItem(item));
    this.processedPagesCount++;

    if (result.skipped) {
      console.log(`STATUS    : SKIPPED (${result.reason || 'Blocked'})`);
      console.log(`VISITED   : ${this.processedPagesCount} pages`);
      return;
    }

    console.log(`STATUS    : ${result.status}`);
    console.log(`FOUND     : ${result.extractedLinks.length} links`);
    console.log(`VISITED   : ${this.processedPagesCount} pages`);

    // Enqueue discovered links if below max depth
    if (item.depth < this.config.maxDepth && this.processedPagesCount < this.config.maxPages) {
      let newlyEnqueued = 0;

      for (const link of result.extractedLinks) {
        if (this.visited.has(link)) {
          continue;
        }

        // Skip non-HTML files and assets (e.g. contributors.txt, images, scripts)
        if (/\.(txt|json|xml|css|js|png|jpg|jpeg|gif|svg|pdf|zip|gz)$/i.test(link)) {
          continue;
        }

        // Domain filtering check
        if (this.config.sameDomainOnly) {
          try {
            const linkDomain = new URL(link).hostname.toLowerCase();
            if (!this.seedDomains.has(linkDomain)) {
              continue; // Skip out-of-domain link
            }
          } catch {
            continue;
          }
        }

        // Subpath / Prefix scoping check
        if (this.config.scopedPathOnly && this.seedPrefixes.length > 0) {
          const inScope = this.seedPrefixes.some((prefix) => link.startsWith(prefix));
          if (!inScope) {
            continue; // Skip link outside seed path prefix
          }
        }

        if (this.visited.size() >= this.config.maxPages * 10) {
          break;
        }

        this.visited.add(link);
        this.queue.enqueue({
          url: link,
          depth: item.depth + 1,
          parent: item.url,
        });
        newlyEnqueued++;
      }

      if (newlyEnqueued > 0) {
        console.log(`ENQUEUED  : ${newlyEnqueued} new URLs`);
      }
    }
  }

  /**
   * Helper method to inspect visited URLs set size.
   */
  getVisitedCount(): number {
    return this.visited.size();
  }
}
