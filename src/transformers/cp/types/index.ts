import { z } from 'zod';

export const TransformedCpDocumentSchema = z.object({
  id: z.string(),
  source: z.literal('cp'),
  plugin: z.literal('cp'),
  title: z.string(),
  category: z.string(),
  difficulty: z.string(),
  url: z.string(),
  text: z.string(),
  metadata: z.object({
    sourceSystem: z.string(),
    tags: z.array(z.string()).default([]),
    charCount: z.number(),
    wordCount: z.number(),
    estimatedTokens: z.number(),
    timeLimit: z.string().optional(),
    memoryLimit: z.string().optional(),
    transformedAt: z.string(),
  }),
});

export type TransformedCpDocument = z.infer<typeof TransformedCpDocumentSchema>;
