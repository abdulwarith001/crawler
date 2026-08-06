import { z } from 'zod';

/**
 * Zod Schema for Wikipedia Crawler Configuration.
 */
export const WikiCrawlConfigSchema = z.object({
  seeds: z.array(z.string().min(1)).min(1, 'At least one seed topic or URL is required'),
  maxDepth: z.number().int().nonnegative().default(3),
  maxPages: z.number().int().positive().default(500),
  concurrency: z.number().int().positive().default(20),
  requestDelayMs: z.number().int().nonnegative().default(10),
  sameDomainOnly: z.boolean().default(true),
  fresh: z.boolean().default(false),
  retryCount: z.number().int().nonnegative().default(3),
  requestTimeoutMs: z.number().int().positive().default(10000),
  outputDir: z.string().default('output/raw/wikipedia'),
  cacheDir: z.string().default('.cache/wikipedia'),
});

export type WikiCrawlConfig = z.infer<typeof WikiCrawlConfigSchema>;
export type WikiCrawlConfigInput = z.input<typeof WikiCrawlConfigSchema>;
