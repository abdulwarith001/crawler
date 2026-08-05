import { z } from 'zod';

export const CrawlConfigSchema = z.object({
  seedUrls: z.array(z.string().url()).min(1, 'At least one seed URL is required'),
  maxDepth: z.number().int().nonnegative().default(5),
  maxPages: z.number().int().positive().default(1000),
  concurrency: z.number().int().positive().default(5),
  requestDelay: z.number().int().nonnegative().default(500),
  sameDomainOnly: z.boolean().default(true),
  scopedPathOnly: z.boolean().default(false),
  respectRobotsTxt: z.boolean().default(false),
  saveHtml: z.boolean().default(true),
  outputFile: z.string().optional(),
});

export type CrawlConfigInput = z.input<typeof CrawlConfigSchema>;
export type CrawlConfig = z.infer<typeof CrawlConfigSchema>;

export interface QueueItem {
  url: string;
  depth: number;
  parent: string | null;
}

export interface CrawledPage {
  url: string;
  parent: string | null;
  depth: number;
  status: number;
  title: string | null;
  html: string | null;
  links: string[];
  crawledAt: string;
}

export interface FetchResult {
  url: string;
  status: number;
  headers: Record<string, string>;
  html: string | null;
  error?: string;
}
