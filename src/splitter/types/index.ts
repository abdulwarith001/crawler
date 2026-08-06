import { z } from 'zod';

/**
 * Split Ratios Schema
 */
export const SplitRatiosSchema = z.object({
  train: z.number().min(0).max(1).default(0.90),
  validation: z.number().min(0).max(1).default(0.05),
  test: z.number().min(0).max(1).default(0.05),
});

export type SplitRatios = z.infer<typeof SplitRatiosSchema>;

/**
 * Dataset Splitter Manifest Schema (split_manifest.json)
 */
export const SplitManifestSchema = z.object({
  corpusVersion: z.string().default('1.0.0'),
  corpusHash: z.string(),
  splitRatios: SplitRatiosSchema,
  randomSeed: z.number(),
  timestamp: z.string(),
  totalDocumentCount: z.number().int().nonnegative(),
  trainCount: z.number().int().nonnegative(),
  validationCount: z.number().int().nonnegative(),
  testCount: z.number().int().nonnegative(),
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
  elapsedTimeMs: z.number().nonnegative(),
  warnings: z.array(z.string()),
  errors: z.array(z.string()),
});

export type SplitReport = z.infer<typeof SplitReportSchema>;

/**
 * Split Assignment Enum/Type
 */
export type SplitAssignment = 'train' | 'validation' | 'test';
