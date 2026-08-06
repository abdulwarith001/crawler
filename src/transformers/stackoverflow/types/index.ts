import { z } from 'zod';

/**
 * Zod Schema for Transformed Document Metadata Statistics.
 */
export const DocumentMetadataSchema = z.object({
  transformedAt: z.string(),
  totalAnswersIncluded: z.number().int().nonnegative(),
  totalCodeBlocksIncluded: z.number().int().nonnegative(),
  totalLines: z.number().int().nonnegative(),
  estimatedTokens: z.number().int().nonnegative(),
});

export type DocumentMetadata = z.infer<typeof DocumentMetadataSchema>;

/**
 * Zod Schema for final JSONL Transformed LLM Stack Overflow Q&A Document.
 * Output target: output/transformed/stackoverflow/{question_id}.jsonl
 */
export const TransformedStackDocSchema = z.object({
  id: z.string(),
  source: z.literal('stackoverflow'),
  questionId: z.number().or(z.string()),
  title: z.string(),
  tags: z.array(z.string()).default([]),
  text: z.string(),
  metadata: DocumentMetadataSchema,
});

export type TransformedStackDoc = z.infer<typeof TransformedStackDocSchema>;
