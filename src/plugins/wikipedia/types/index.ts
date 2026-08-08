import { z } from 'zod';

/**
 * Zod Schema for BFS Queue Item in Wikipedia Collector.
 */
export const QueueItemSchema = z.object({
  url: z.string().url(),
  depth: z.number().int().nonnegative(),
  parentUrl: z.string().url().nullable(),
  score: z.number().optional(),
  discoveredBySeeds: z.array(z.string()).optional(),
});

export type QueueItem = z.infer<typeof QueueItemSchema>;

/**
 * Zod Schema for Raw Wikipedia Article Record.
 * Strictly stores raw uncleaned HTML, infobox HTML, categories, references, and internal links.
 */
export const WikiArticleSchema = z.object({
  url: z.string().url(),
  title: z.string(),
  depth: z.number().int().nonnegative(),
  html: z.string(),
  infoboxHtml: z.string().optional(),
  categories: z.array(z.string()).default([]),
  references: z.array(z.string()).default([]),
  links: z.array(z.string()).default([]),
  revision: z.string().optional(),
  collectedAt: z.string(),
});

export type WikiArticle = z.infer<typeof WikiArticleSchema>;

/**
 * Zod Schema for the final collected Wikipedia Dataset.
 * Saved as output/wikipedia/{seed}.json.
 */
export const RawWikiDatasetSchema = z.object({
  seed: z.string().min(1),
  seedUrl: z.string().url(),
  totalArticles: z.number().int().nonnegative(),
  collectedAt: z.string(),
  articles: z.array(WikiArticleSchema),
});

export type RawWikiDataset = z.infer<typeof RawWikiDatasetSchema>;
