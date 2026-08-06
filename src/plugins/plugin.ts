import type { CheerioAPI } from 'cheerio';

export interface CrawledPage {
  url: string;
  parent?: string | null;
  depth: number;
  status: number;
  title: string;
  html: string;
  links: string[];
  crawledAt: string;
}

/**
 * Generic Plugin Interface for the Extraction Engine.
 *
 * Responsibility:
 * - Define the contract for independent domain extractors (e.g. Products, Articles, Generators, Jobs).
 * - Every plugin determines whether it supports a page via `canExtract(page, $)` and extracts data via `extract(page, $)`.
 * - The Extraction Engine executes plugins polymorphically without ever knowing the domain schema.
 */
export interface Plugin<T = unknown> {
  /** Unique human-readable name of the plugin */
  readonly name: string;

  /**
   * Evaluates if this plugin can extract structured data from a given crawled page
   * using both page metadata and full Cheerio DOM selectors.
   *
   * @param page CrawledPage instance containing url, title, depth, status, etc.
   * @param $ Pre-parsed Cheerio DOM document
   */
  canExtract(page: CrawledPage, $: CheerioAPI): boolean;

  /**
   * Extracts domain-specific structured data from the page using the provided Cheerio instance.
   *
   * @param page CrawledPage instance
   * @param $ Pre-parsed Cheerio DOM document
   * @returns Extracted data object of type T, or null if page yields no valid data.
   */
  extract(page: CrawledPage, $: CheerioAPI): Promise<T | null> | T | null;
}
