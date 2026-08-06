import { z } from 'zod';

/**
 * Zod Schema for Transformed Document Metadata Statistics.
 */
export const DocumentMetadataSchema = z.object({
  transformedAt: z.string(),
  totalSectionsIncluded: z.number().int().nonnegative(),
  totalTablesIncluded: z.number().int().nonnegative(),
  totalLines: z.number().int().nonnegative(),
  estimatedTokens: z.number().int().nonnegative(),
});

export type DocumentMetadata = z.infer<typeof DocumentMetadataSchema>;

/**
 * Zod Schema for final JSONL Transformed LLM Wikipedia Factual Document.
 * Output target: output/transformed/wikipedia/{slug}.jsonl
 */
export const TransformedWikiDocSchema = z.object({
  id: z.string(),
  source: z.literal('wikipedia'),
  title: z.string(),
  url: z.string().default(''),
  text: z.string(),
  metadata: DocumentMetadataSchema,
});

export type TransformedWikiDoc = z.infer<typeof TransformedWikiDocSchema>;
