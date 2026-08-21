import { z } from 'zod';

export const TokenizerPreparationConfigSchema = z.object({
  inputDir: z.string().default('output/selected'),
  selectionReportPath: z.string().default('output/selected/selection_report.json'),
  outputDir: z.string().default('output/tokenizer'),
  targetTokens: z.number().int().positive().default(100_000_000),
  seed: z.number().int().default(42),
  shuffle: z.boolean().default(true),
  sourceOverrides: z.record(z.string(), z.number().int().positive()).default({}),
});

export type TokenizerPreparationConfig = z.infer<typeof TokenizerPreparationConfigSchema>;
