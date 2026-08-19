import { z } from 'zod';

/**
 * Split Ratios Schema
 */
export const SplitRatiosSchema = z.object({
  train: z.number().min(0).max(1).default(0.95),
  validation: z.number().min(0).max(1).default(0.03),
  test: z.number().min(0).max(1).default(0.02),
});

export type SplitRatios = z.infer<typeof SplitRatiosSchema>;

/**
 * Per-source split statistics schema
 */
export const SplitSourceStatsSchema = z.object({
  source: z.string(),
  candidateDocuments: z.number().int().nonnegative(),
  candidateTokens: z.number().int().nonnegative(),
  trainDocuments: z.number().int().nonnegative(),
  trainTokens: z.number().int().nonnegative(),
  validationDocuments: z.number().int().nonnegative(),
  validationTokens: z.number().int().nonnegative(),
  testDocuments: z.number().int().nonnegative(),
  testTokens: z.number().int().nonnegative(),
});

export type SplitSourceStats = z.infer<typeof SplitSourceStatsSchema>;

/**
 * Dataset Splitter Manifest Schema (split_manifest.json)
 */
export const SplitManifestSchema = z.object({
  corpusVersion: z.string().default('1.0.0'),
  corpusHash: z.string().default(''),
  splitRatios: SplitRatiosSchema,
  randomSeed: z.number(),
  timestamp: z.string(),
  totalDocumentCount: z.number().int().nonnegative(),
  trainCount: z.number().int().nonnegative(),
  validationCount: z.number().int().nonnegative(),
  testCount: z.number().int().nonnegative(),
  totalTokens: z.number().int().nonnegative().optional(),
  trainTokens: z.number().int().nonnegative().optional(),
  validationTokens: z.number().int().nonnegative().optional(),
  testTokens: z.number().int().nonnegative().optional(),
  sources: z.record(z.string(), SplitSourceStatsSchema).optional(),
  generatedFiles: z.array(z.string()),
});

export type SplitManifest = z.infer<typeof SplitManifestSchema>;

/**
 * Dataset Splitter Report Schema (split_report.json)
 */
export const SplitReportSchema = z.object({
  documentsProcessed: z.number().int().nonnegative(),
  trainDocuments: z.number().int().nonnegative(),
  validationDocuments: z.number().int().nonnegative(),
  testDocuments: z.number().int().nonnegative(),
  sources: z.record(z.string(), SplitSourceStatsSchema).optional(),
  elapsedTimeMs: z.number().nonnegative(),
  warnings: z.array(z.string()),
  errors: z.array(z.string()),
});

export type SplitReport = z.infer<typeof SplitReportSchema>;

export type SplitAssignment = 'train' | 'validation' | 'test';
