import { z } from 'zod';

/**
 * Zod Schema for Wikipedia Extractor Configuration.
 */
export const ExtractorConfigSchema = z.object({
  inputDir: z.string().default('output/raw/wikipedia'),
  outputDir: z.string().default('output/extracted/wikipedia'),
  overwrite: z.boolean().default(true),
});

export type ExtractorConfig = z.infer<typeof ExtractorConfigSchema>;
export type ExtractorConfigInput = z.input<typeof ExtractorConfigSchema>;
