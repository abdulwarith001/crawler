import { QueueItem, CrawledPage } from '../types/index.js';
import { IFetcher } from '../network/fetcher.js';
import { RateLimiter } from '../network/rateLimiter.js';
import { IRobotsParser } from '../network/robots.js';
import { LinkExtractor } from '../parser/linkExtractor.js';
import { IStorage } from '../storage/storage.js';

export interface WorkerResult {
  url: string;
  status: number;
  extractedLinks: string[];
  skipped?: boolean;
  reason?: string;
}

export interface WorkerDependencies {
  fetcher: IFetcher;
  rateLimiter: RateLimiter;
  robotsParser?: IRobotsParser | null;
  storage: IStorage;
  respectRobotsTxt?: boolean;
}

/**
 * Worker responsibility:
 * Encapsulates the execution pipeline for processing a single QueueItem:
 * Robots permission check -> Rate limit throttle -> HTTP Fetch -> Link Extraction -> Storage Persistence.
 */
export class Worker {
  private fetcher: IFetcher;
  private rateLimiter: RateLimiter;
  private robotsParser?: IRobotsParser | null;
  private storage: IStorage;
  private respectRobotsTxt: boolean;

  constructor(deps: WorkerDependencies) {
    this.fetcher = deps.fetcher;
    this.rateLimiter = deps.rateLimiter;
    this.robotsParser = deps.robotsParser;
    this.storage = deps.storage;
    this.respectRobotsTxt = deps.respectRobotsTxt ?? false;
  }

  /**
   * Processes a single item from the crawl queue.
   * Guaranteed never to throw or crash the crawler; captures failures in WorkerResult.
   */
  async processItem(item: QueueItem): Promise<WorkerResult> {
    try {
      // 1. Robots.txt Politeness Check
      if (this.respectRobotsTxt && this.robotsParser) {
        const isAllowed = await this.robotsParser.isAllowed(item.url);
        if (!isAllowed) {
          return {
            url: item.url,
            status: 403,
            extractedLinks: [],
            skipped: true,
            reason: 'Blocked by robots.txt',
          };
        }
      }

      // 2. Domain Rate Limiting
      await this.rateLimiter.throttle(item.url);

      // 3. HTTP Page Download
      const fetchResult = await this.fetcher.fetch(item.url);

      // 4. Link & Metadata Extraction
      let title: string | null = null;
      let links: string[] = [];

      if (fetchResult.html) {
        const extracted = LinkExtractor.extract(fetchResult.html, fetchResult.url);
        title = extracted.title;
        links = extracted.links;
      }

      // 5. Construct CrawledPage record
      const crawledPage: CrawledPage = {
        url: fetchResult.url,
        parent: item.parent,
        depth: item.depth,
        status: fetchResult.status,
        title,
        html: fetchResult.html,
        links,
        crawledAt: new Date().toISOString(),
      };

      // 6. Persist to Storage
      await this.storage.savePage(crawledPage);

      return {
        url: fetchResult.url,
        status: fetchResult.status,
        extractedLinks: links,
      };
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : String(err);
      return {
        url: item.url,
        status: 0,
        extractedLinks: [],
        skipped: true,
        reason: errorMessage,
      };
    }
  }
}
