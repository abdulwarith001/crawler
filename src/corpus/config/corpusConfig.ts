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
});

export type CorpusConfig = z.infer<typeof CorpusConfigSchema>;
export type CorpusConfigInput = z.input<typeof CorpusConfigSchema>;
