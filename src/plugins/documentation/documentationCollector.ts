import pLimit from 'p-limit';
import { DocConfigLoader } from './config/docConfigLoader.js';
import { DocCrawlConfig, DocCrawlConfigInput } from './config/docConfig.js';
import { CompositeUrlFilter } from './filters/compositeUrlFilter.js';
import { BfsQueue } from './queue/bfsQueue.js';
import { IDocQueue } from './queue/queueInterface.js';
import { DocFetcher } from './fetcher/docFetcher.js';
import { IDocFetcher } from './fetcher/fetcherInterface.js';
import { DocStorage } from './storage/docStorage.js';
import { RawDocDataset, RawDocPage, QueueItem } from './types/index.js';

export type ProgressCallback = (message: string) => void;

/**
 * DocumentationCollector Master Orchestrator:
 * Executes generic BFS documentation crawling across any target documentation site.
 * Responsibilities:
 * - Enforce depth, page limits, concurrency delays, and domain/path filters.
 * - Manage resumable checkpoint state for crash-recovery.
 * - Export raw JSON dataset to output/raw/documentation/{domain}.json.
 */
export class DocumentationCollector {
  private readonly configLoader: DocConfigLoader;

  constructor(
    private readonly customQueue?: IDocQueue,
    private readonly customFetcher?: IDocFetcher
  ) {
    this.configLoader = new DocConfigLoader();
  }

  /**
   * Runs the BFS crawl pipeline for a given seed URL or config.
   *
   * @param input Seed URL string (e.g. "https://react.dev") or partial config object
   * @param onProgress Optional progress logging callback
   * @returns RawDocDataset object
   */
  public async collect(
    input: string | DocCrawlConfigInput,
    onProgress?: ProgressCallback
  ): Promise<RawDocDataset> {
    const rawInput: DocCrawlConfigInput = typeof input === 'string' ? { seedUrl: input } : input;
    const config = this.configLoader.load(rawInput);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log('Starting Documentation Collector\n');
    log(`Loaded seed:\n${config.seedUrl}\n`);

    const filter = new CompositeUrlFilter(config);
    const storage = new DocStorage(config);
    const domainSlug = storage.getDomainSlug(config.seedUrl);

    const queue: IDocQueue = this.customQueue || new BfsQueue(config);
    const fetcher: IDocFetcher = this.customFetcher || new DocFetcher(config);

    if (config.fresh) {
      await queue.clearCheckpoint(domainSlug);
    }

    // Attempt to load existing queue checkpoint for resume support
    const restored = !config.fresh && (await queue.loadCheckpoint(domainSlug));
    if (restored) {
      log(`[Resume Mode] Restored queue checkpoint for "${domainSlug}". Resuming crawl...`);
    } else {
      // Seed the initial crawl
      const seedFilterRes = filter.normalizeAndFilter(config.seedUrl, config.seedUrl);
      if (seedFilterRes.normalizedUrl) {
        queue.enqueue({
          url: seedFilterRes.normalizedUrl,
          depth: 0,
          parentUrl: null,
        });
      }
    }

    // Pre-populate visited set with URLs already saved on disk to prevent duplicate fetching
    if (!config.fresh) {
      const existingUrls = await storage.loadExistingUrls(domainSlug);
      if (existingUrls.length > 0) {
        for (const url of existingUrls) {
          queue.markVisited(url);
        }
        log(`[Resume Mode] Pre-loaded ${existingUrls.length.toLocaleString()} existing URLs from disk for "${domainSlug}".`);
      }
    }

    const collectedPages: RawDocPage[] = [];
    let totalCollectedPages = 0;
    const workerLimit = pLimit(config.concurrency);
    let consecutiveErrors = 0;

    try {
      while (queue.size() > 0 && totalCollectedPages < config.maxPages) {
        // Bail out if too many consecutive fetch errors for this domain
        if (consecutiveErrors >= config.maxErrorsPerDomain) {
          log(`\n⛔ [Max Errors Reached] ${consecutiveErrors} consecutive fetch failures for "${domainSlug}". Skipping remaining pages and moving on.\n`);
          break;
        }

        // Dequeue a batch of items up to concurrency limit
        const batchItems: QueueItem[] = [];
        while (
          queue.size() > 0 &&
          batchItems.length < config.concurrency &&
          totalCollectedPages + batchItems.length < config.maxPages
        ) {
          const item = queue.dequeue();
          if (item && !queue.isVisited(item.url)) {
            queue.markVisited(item.url);
            batchItems.push(item);
          }
        }

        if (batchItems.length === 0) break;

        const batchPages: RawDocPage[] = [];
        let batchErrors = 0;

        const batchPromises = batchItems.map((item) =>
          workerLimit(async () => {
            const page = await fetcher.fetchPage(item.url, item.depth);
            if (page) {
              batchPages.push(page);
              collectedPages.push(page);
              totalCollectedPages++;
              log(
                `  [Page ${totalCollectedPages}/${config.maxPages} | Depth ${item.depth}] ${item.url} (Queued: ${queue.size()})`
              );

              // Discover and filter internal child links
              for (const rawLink of page.links) {
                const filterRes = filter.normalizeAndFilter(rawLink, item.url);
                if (filterRes.allowed && filterRes.normalizedUrl) {
                  queue.enqueue({
                    url: filterRes.normalizedUrl,
                    depth: item.depth + 1,
                    parentUrl: item.url,
                  });
                }
              }
            } else {
              batchErrors++;
            }
          })
        );

        await Promise.all(batchPromises);

        // Track consecutive errors: reset on any success, accumulate on all-fail batches
        if (batchPages.length > 0) {
          consecutiveErrors = 0;
        } else {
          consecutiveErrors += batchErrors;
        }

        // Stream batch pages to disk immediately to free memory
        if (batchPages.length > 0) {
          await storage.appendPages(domainSlug, batchPages);
        }

        // Periodically save checkpoint
        if (totalCollectedPages > 0 && totalCollectedPages % 100 === 0) {
          await queue.saveCheckpoint(domainSlug);
          log(`  💾 [Checkpoint Saved] ${totalCollectedPages} pages persisted to cache.`);
        }

        // Respect rate-limiting request delay between batch runs
        if (config.requestDelayMs > 0 && queue.size() > 0) {
          await new Promise((res) => setTimeout(res, config.requestDelayMs));
        }
      }
    } catch (err: any) {
      log(`⚠️ Notice: Site "${config.seedUrl}" collection stopped (${err.message || String(err)}).`);
    }

    // Finalize dataset file from streamed pages
    const savedFilePath = await storage.saveStreamedDataset(
      config.seedUrl,
      domainSlug,
      config.maxDepth,
      collectedPages
    );

    // Crawl complete: clear queue checkpoint
    await queue.clearCheckpoint(domainSlug);

    const dataset: RawDocDataset = {
      domain: domainSlug,
      seedUrl: config.seedUrl,
      totalPages: totalCollectedPages,
      collectedAt: new Date().toISOString(),
      pages: collectedPages,
    };

    const filterStats = filter.getStats();

    log(`Visited:\n${totalCollectedPages} pages\n`);
    log(`Queued:\n${queue.size()} pages\n`);
    log(`Skipped:\n${filterStats.skippedCount} pages\n`);
    log(`Saved:\n${savedFilePath}`);

    return dataset;
  }

  /**
   * Runs batch crawl across multiple documentation sites concurrently.
   *
   * @param inputs Array of seed URLs or configuration objects
   * @param commonConfig Common default crawl options
   * @param onProgress Optional progress logging callback
   * @returns Array of collected RawDocDataset objects
   */
  public async collectBatch(
    inputs: (string | DocCrawlConfigInput)[],
    commonConfig: Partial<DocCrawlConfigInput> = {},
    onProgress?: ProgressCallback
  ): Promise<RawDocDataset[]> {
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const datasets: RawDocDataset[] = [];
    const siteConcurrency = commonConfig.siteConcurrency || 6; // Read site concurrency from config
    const siteLimit = pLimit(siteConcurrency);
    let completedCount = 0;

    log(`[Batch Collector] Starting parallel collection for ${inputs.length} documentation sites (${siteConcurrency} sites in parallel)...\n`);

    const tasks = inputs.map((item) =>
      siteLimit(async () => {
        const inputObj: DocCrawlConfigInput =
          typeof item === 'string' ? { ...commonConfig, seedUrl: item } : { ...commonConfig, ...item };

        try {
          const dataset = await this.collect(inputObj, log);
          // Only retain metadata summary in array to keep memory flat
          datasets.push({
            domain: dataset.domain,
            seedUrl: dataset.seedUrl,
            totalPages: dataset.totalPages,
            collectedAt: dataset.collectedAt,
            pages: [],
          });
          completedCount++;
          log(`\n✅ [Batch Progress] Completed (${completedCount}/${inputs.length}): ${dataset.domain} (${dataset.totalPages} pages)\n`);
        } catch (err) {
          completedCount++;
          log(`\n❌ [Batch Error] Failed to collect site "${typeof item === 'string' ? item : item.seedUrl}": ${err instanceof Error ? err.message : String(err)}\n`);
        }
      })
    );

    await Promise.all(tasks);
    return datasets;
  }
}
