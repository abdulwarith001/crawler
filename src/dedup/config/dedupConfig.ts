import { z } from 'zod';

/**
 * Zod Schema for Deduplication Engine Configuration.
 */
export const DedupConfigSchema = z.object({
  corpusInputPath: z.string().default('output/validated'),
  deduplicatedOutputPath: z.string().default('output/deduplicated/deduplicated.jsonl'),
  reportOutputPath: z.string().default('output/deduplicated/duplicates_removed.json'),
  simHashMaxHammingDistance: z.number().int().min(0).max(64).default(4),
  minHashJaccardThreshold: z.number().min(0.0).max(1.0).default(0.85),
  shingleSize: z.number().int().min(1).default(5),
  numHashes: z.number().int().min(8).default(64),
  batchSize: z.number().int().positive().default(1000),
  resume: z.boolean().default(false),
});

export type DedupConfig = z.infer<typeof DedupConfigSchema>;
export type DedupConfigInput = z.input<typeof DedupConfigSchema>;
