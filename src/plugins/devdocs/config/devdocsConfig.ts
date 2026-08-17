import { z } from 'zod';

export const DevDocsConfigSchema = z.object({
  slugs: z.array(z.string()).default([]),
  concurrency: z.number().int().positive().default(8),
  requestTimeoutMs: z.number().int().positive().default(30000),
  outputDir: z.string().default('output/raw/devdocs'),
  forceRefresh: z.boolean().default(false),
});

export type DevDocsConfig = z.infer<typeof DevDocsConfigSchema>;
export type DevDocsConfigInput = z.input<typeof DevDocsConfigSchema>;
