import { z } from 'zod';

/**
 * Zod Schema for Transformed Document Metadata Statistics.
 */
export const DocumentMetadataSchema = z.object({
  transformedAt: z.string(),
  totalFilesIncluded: z.number().int().nonnegative(),
  totalLines: z.number().int().nonnegative(),
  estimatedTokens: z.number().int().nonnegative(),
});

export type DocumentMetadata = z.infer<typeof DocumentMetadataSchema>;

/**
 * Zod Schema for final JSONL Transformed LLM Document.
 * Output target: output/transformed/github/{slug}.jsonl
 */
export const TransformedDocumentSchema = z.object({
  id: z.string(),
  source: z.literal('github'),
  title: z.string().optional(),
  repository: z.string(),
  language: z.string().default('Unknown'),
  license: z.string().default('Unknown'),
  text: z.string(),
  metadata: DocumentMetadataSchema,
});

export type TransformedDocument = z.infer<typeof TransformedDocumentSchema>;
