import { z } from 'zod';

/**
 * Zod Schema for Documentation Extractor Configuration.
 */
export const ExtractorConfigSchema = z.object({
  inputDir: z.string().default('output/raw/documentation'),
  outputDir: z.string().default('output/extracted/documentation'),
  overwrite: z.boolean().default(true),
});

export type ExtractorConfig = z.infer<typeof ExtractorConfigSchema>;
export type ExtractorConfigInput = z.input<typeof ExtractorConfigSchema>;
