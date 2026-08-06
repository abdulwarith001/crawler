import { z } from 'zod';

/**
 * Zod Schema for GitHub Transformer Configuration.
 */
export const TransformerConfigSchema = z.object({
  inputDir: z.string().default('output/extracted/github'),
  outputDir: z.string().default('output/transformed/github'),
  maxFileSizeBytes: z.number().int().positive().default(500_000),
  overwrite: z.boolean().default(true),
});

export type TransformerConfig = z.infer<typeof TransformerConfigSchema>;
export type TransformerConfigInput = z.input<typeof TransformerConfigSchema>;
