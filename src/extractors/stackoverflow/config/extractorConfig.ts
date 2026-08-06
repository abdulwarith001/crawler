import { z } from 'zod';

/**
 * Zod Schema for Stack Overflow Extractor Configuration.
 */
export const ExtractorConfigSchema = z.object({
  inputDir: z.string().default('output/raw/stackoverflow'),
  outputDir: z.string().default('output/extracted/stackoverflow'),
  overwrite: z.boolean().default(true),
});

export type ExtractorConfig = z.infer<typeof ExtractorConfigSchema>;
export type ExtractorConfigInput = z.input<typeof ExtractorConfigSchema>;
