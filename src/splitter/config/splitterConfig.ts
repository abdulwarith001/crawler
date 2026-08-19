import { z } from 'zod';

/**
 * Zod Schema for Splitter Configuration
 */
export const SplitterConfigSchema = z.object({
  inputDir: z.string().optional(),
  inputPath: z.string().default('output/corpus/corpus.jsonl'),
  outputDir: z.string().default('output/datasets'),
  trainRatio: z.number().min(0).max(1).default(0.90),
  validationRatio: z.number().min(0).max(1).default(0.05),
  testRatio: z.number().min(0).max(1).default(0.05),
  seed: z.number().int().default(42),
  shuffle: z.boolean().default(true),
  manifestOutputPath: z.string().optional(),
});

export type SplitterConfigInput = Partial<z.input<typeof SplitterConfigSchema>>;
export type SplitterConfig = z.infer<typeof SplitterConfigSchema>;
