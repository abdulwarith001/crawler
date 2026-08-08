import { z } from 'zod';

/**
 * Zod Schema for Transformed Document Metadata Statistics.
 */
export const DocumentMetadataSchema = z.object({
  transformedAt: z.string(),
  totalSectionsIncluded: z.number().int().nonnegative(),
  totalCodeBlocksIncluded: z.number().int().nonnegative().optional(),
  totalLines: z.number().int().nonnegative(),
  estimatedTokens: z.number().int().nonnegative(),
});

export type DocumentMetadata = z.infer<typeof DocumentMetadataSchema>;

/**
 * Zod Schema for final JSONL Transformed LLM Documentation Document.
 * Output target: output/transformed/documentation/{slug}.jsonl
 */
export const TransformedDocDocSchema = z.object({
  id: z.string(),
  source: z.literal('documentation'),
  title: z.string(),
  url: z.string().url().or(z.string()),
  text: z.string(),
  metadata: DocumentMetadataSchema,
});

export type TransformedDocDoc = z.infer<typeof TransformedDocDocSchema>;
