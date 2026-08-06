import { z } from 'zod';

/**
 * Zod Schema for BFS Queue item tracking.
 */
export const QueueItemSchema = z.object({
  url: z.string().url('Invalid queue URL'),
  depth: z.number().int().nonnegative('Depth must be a non-negative integer'),
  parentUrl: z.string().url().nullable().default(null),
});

export type QueueItem = z.infer<typeof QueueItemSchema>;

/**
 * Zod Schema for a raw collected Documentation Page.
 * Stores raw HTML, response headers, language, title, and discovered links.
 * Strictly no cleaning or extraction applied at this stage.
 */
export const RawDocPageSchema = z.object({
  url: z.string().url(),
  title: z.string().default(''),
  status: z.number().int().positive(),
  depth: z.number().int().nonnegative(),
  html: z.string(),
  headers: z.record(z.string(), z.string()).default({}),
  language: z.string().default('en'),
  collectedAt: z.string().datetime().or(z.string()),
  links: z.array(z.string()).default([]),
});

export type RawDocPage = z.infer<typeof RawDocPageSchema>;

/**
 * Zod Schema for the final collected Documentation Website Dataset.
 * One file per documentation website domain.
 */
export const RawDocDatasetSchema = z.object({
  domain: z.string().min(1),
  seedUrl: z.string().url(),
  totalPages: z.number().int().nonnegative(),
  collectedAt: z.string(),
  pages: z.array(RawDocPageSchema),
});

export type RawDocDataset = z.infer<typeof RawDocDatasetSchema>;
