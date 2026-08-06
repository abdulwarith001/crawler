import { z } from 'zod';

/**
 * Zod Schema for GitHub Extractor Configuration.
 */
export const ExtractorConfigSchema = z.object({
  inputDir: z.string().default('output/raw/github'),
  outputDir: z.string().default('output/extracted/github'),
  overwrite: z.boolean().default(true),
});

export type ExtractorConfig = z.infer<typeof ExtractorConfigSchema>;
export type ExtractorConfigInput = z.input<typeof ExtractorConfigSchema>;
