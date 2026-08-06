import { z } from 'zod';

/**
 * Zod Schema for Documentation Transformer Configuration.
 */
export const TransformerConfigSchema = z.object({
  inputDir: z.string().default('output/extracted/documentation'),
  outputDir: z.string().default('output/transformed/documentation'),
  overwrite: z.boolean().default(true),
});

export type TransformerConfig = z.infer<typeof TransformerConfigSchema>;
export type TransformerConfigInput = z.input<typeof TransformerConfigSchema>;
