import { z } from 'zod';
import { BookFormatSchema, type BookFormat } from '../../plugins/books/types/index.js';

export { BookFormatSchema, type BookFormat };

/**
 * Discovered Book Record Schema.
 */
export const DiscoveredBookSchema = z.object({
  title: z.string(),
  author: z.string().optional(),
  url: z.string().url(),
  format: BookFormatSchema,
  source: z.string().url(),
  sourceDomain: z.string(),
  category: z.string().optional(),
  license: z.string().optional(),
  fileSizeBytes: z.number().int().nonnegative().optional(),
  contentType: z.string().optional(),
  discoveredAt: z.string(),
});
export type DiscoveredBook = z.infer<typeof DiscoveredBookSchema>;

/**
 * Discovery Crawling Controls Schema.
 */
export const DiscoveryConfigSchema = z.object({
  sources: z.array(z.string().url()).default([]),
  tags: z.array(z.string()).default([]),
  topics: z.array(z.string()).default([]),
  providers: z.array(z.string()).default(['all']),
  maxDepth: z.number().int().nonnegative().default(3),
  maxPages: z.number().int().positive().default(100),
  maxBooks: z.number().int().positive().default(500),
  requestDelayMs: z.number().int().nonnegative().default(500),
  requestTimeoutMs: z.number().int().positive().default(20000),
  concurrency: z.number().int().positive().default(4),
  allowedDomains: z.array(z.string()).default([]),
  allowedFormats: z.array(BookFormatSchema).default(['pdf', 'epub', 'txt', 'html', 'md']),
  outputFile: z.string().default('output/discovered/books.json'),
  existingBooksConfigPath: z.string().default('config/json/books.json'),
  minFileSizeBytes: z.number().int().nonnegative().default(10240), // 10 KB min to avoid stubs
  userAgent: z.string().default('Mozilla/5.0 (Windows NT 10.0; Win64; x64) BookDiscoveryBot/1.0'),
});
export type DiscoveryConfig = z.infer<typeof DiscoveryConfigSchema>;

/**
 * Raw candidate extracted from crawled source pages before validation.
 */
export interface RawBookCandidate {
  url: string;
  sourceUrl: string;
  sourceDomain: string;
  anchorText?: string;
  contextTitle?: string;
  author?: string;
  category?: string;
  license?: string;
  formatHint?: BookFormat;
}

/**
 * Summary metrics of a discovery run.
 */
export interface DiscoverySummary {
  totalSources: number;
  pagesCrawled: number;
  linksFound: number;
  candidatesFound: number;
  validBooks: number;
  existingDuplicates: number;
  newBooks: number;
  outputFile: string;
  discoveredBooks: DiscoveredBook[];
}

/**
 * Extensible Book Source Adapter Interface.
 */
export interface BookSourceAdapter {
  name: string;
  canHandle(sourceUrl: string): boolean;
  discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void,
    cache?: any
  ): Promise<RawBookCandidate[]>;
}
