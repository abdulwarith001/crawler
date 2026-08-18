import { z } from 'zod';

/**
 * Zod Schema for Generic Corpus Builder Configuration.
 */
export const CorpusConfigSchema = z.object({
  dedupInputPath: z.string().default('output/deduplicated/deduplicated.jsonl'),
  validatedInputDir: z.string().default('output/validated'),
  outputCorpusPath: z.string().default('output/corpus/corpus.jsonl'),
  skipInvalidRecords: z.boolean().default(true),
  overwrite: z.boolean().default(true),
  maxTotalTokens: z.number().int().positive().optional(),
  sourceBudgets: z.record(z.string(), z.number().int().positive()).optional(),
  githubLanguageBudgets: z.record(z.string(), z.number().int().positive()).optional(),
});

export type CorpusConfig = z.infer<typeof CorpusConfigSchema>;
export type CorpusConfigInput = Partial<z.input<typeof CorpusConfigSchema>>;
