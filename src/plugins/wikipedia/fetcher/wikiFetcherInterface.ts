import { WikiArticle } from '../types/index.js';

/**
 * Interface contract for Wikipedia Article Fetcher & Harvester.
 */
export interface IWikiFetcher {
  fetchArticle(url: string, depth: number): Promise<WikiArticle | null>;
}
