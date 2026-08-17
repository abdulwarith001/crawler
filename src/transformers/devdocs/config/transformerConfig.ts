import { z } from 'zod';

export const DevDocsTransformerConfigSchema = z.object({
  inputDir: z.string().default('output/extracted/devdocs'),
  outputDir: z.string().default('output/transformed'),
  outputFile: z.string().default('output/transformed/devdocs.jsonl'),
  overwrite: z.boolean().default(true),
  minCharsPerArticle: z.number().default(20),
});

export type DevDocsTransformerConfig = z.infer<typeof DevDocsTransformerConfigSchema>;
export type DevDocsTransformerConfigInput = z.input<typeof DevDocsTransformerConfigSchema>;
