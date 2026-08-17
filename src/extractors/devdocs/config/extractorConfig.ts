import { z } from 'zod';

export const DevDocsExtractorConfigSchema = z.object({
  inputDir: z.string().default('output/raw/devdocs'),
  outputDir: z.string().default('output/extracted/devdocs'),
  overwrite: z.boolean().default(true),
});

export type DevDocsExtractorConfig = z.infer<typeof DevDocsExtractorConfigSchema>;
export type DevDocsExtractorConfigInput = z.input<typeof DevDocsExtractorConfigSchema>;
