import { z } from 'zod';

export const DevDocsMetadataSchema = z.object({
  slug: z.string(),
  path: z.string(),
  name: z.string(),
  type: z.string().nullable().optional(),
  version: z.string().nullable().optional(),
  release: z.string().nullable().optional(),
  attribution: z.string().nullable().optional(),
  homeUrl: z.string().nullable().optional(),
  sourceCodeUrl: z.string().nullable().optional(),
  totalLines: z.number().nullable().optional(),
  estimatedTokens: z.number(),
  crawledAt: z.string().nullable().optional(),
});

export type DevDocsMetadata = z.infer<typeof DevDocsMetadataSchema>;

export const TransformedDevDocsDocumentSchema = z.object({
  id: z.string(),
  source: z.literal('devdocs'),
  title: z.string(),
  technology: z.string(),
  version: z.string().optional(),
  text: z.string(),
  metadata: DevDocsMetadataSchema,
});

export type TransformedDevDocsDocument = z.infer<typeof TransformedDevDocsDocumentSchema>;
