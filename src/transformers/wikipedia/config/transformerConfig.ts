import { z } from 'zod';

/**
 * Zod Schema for Wikipedia Transformer Configuration.
 */
export const TransformerConfigSchema = z.object({
  inputDir: z.string().default('output/extracted/wikipedia'),
  outputDir: z.string().default('output/transformed/wikipedia'),
  overwrite: z.boolean().default(true),
});

export type TransformerConfig = z.infer<typeof TransformerConfigSchema>;
export type TransformerConfigInput = z.input<typeof TransformerConfigSchema>;
