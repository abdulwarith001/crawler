import { z } from 'zod';
import { RawCpProblemSchema } from '../../../plugins/cp/types/index.js';

export const ExtractedCpProblemSchema = RawCpProblemSchema.extend({
  charCount: z.number(),
  wordCount: z.number(),
  estimatedTokens: z.number(),
  difficulty: z.enum(['introductory', 'medium', 'hard', 'advanced']).default('medium'),
});

export type ExtractedCpProblem = z.infer<typeof ExtractedCpProblemSchema>;

export const ExtractedCpDatasetSchema = z.object({
  source: z.string(),
  totalExtracted: z.number(),
  extractedAt: z.string(),
  problems: z.array(ExtractedCpProblemSchema),
});

export type ExtractedCpDataset = z.infer<typeof ExtractedCpDatasetSchema>;
