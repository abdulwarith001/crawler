import { RawDocPage } from '../types/index.js';

export interface IDocFetcher {
  /**
   * Fetches a raw documentation web page over HTTP.
   *
   * @param url Target page URL
   * @param depth Current crawl depth
   * @returns RawDocPage instance or null if fetch fails/unreachable
   */
  fetchPage(url: string, depth: number): Promise<RawDocPage | null>;
}
