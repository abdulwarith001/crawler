import { CrawledPage } from '../types/index.js';

/**
 * Generic Storage interface.
 * Decouples the crawler execution logic from the storage destination.
 */
export interface IStorage {
  /**
   * Persists a single crawled page result.
   */
  savePage(page: CrawledPage): Promise<void>;

  /**
   * Persists multiple crawled page results in bulk.
   */
  saveMany(pages: CrawledPage[]): Promise<void>;

  /**
   * Flushes pending writes and finalizes output artifacts.
   */
  finish(): Promise<void>;
}
