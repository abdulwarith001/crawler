import { z } from 'zod';

/**
 * Zod Schema for Stack Overflow Transformer Configuration.
 */
export const TransformerConfigSchema = z.object({
  inputDir: z.string().default('output/extracted/stackoverflow'),
  outputDir: z.string().default('output/transformed/stackoverflow'),
  overwrite: z.boolean().default(true),
});

export type TransformerConfig = z.infer<typeof TransformerConfigSchema>;
export type TransformerConfigInput = z.input<typeof TransformerConfigSchema>;
