import { z } from 'zod';
import { AllocationObjectiveSchema } from '../config/splitterConfig.js';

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
  entityType: z.string().optional(),
  uniqueGroupsCount: z.number().int().nonnegative().optional(),
  candidateDocuments: z.number().int().nonnegative(),
  candidateTokens: z.number().int().nonnegative(),
  trainDocuments: z.number().int().nonnegative(),
  trainTokens: z.number().int().nonnegative(),
  trainGroups: z.number().int().nonnegative().optional(),
  validationDocuments: z.number().int().nonnegative(),
  validationTokens: z.number().int().nonnegative(),
  valGroups: z.number().int().nonnegative().optional(),
  testDocuments: z.number().int().nonnegative(),
  testTokens: z.number().int().nonnegative(),
  testGroups: z.number().int().nonnegative().optional(),
  achievedRatios: z
    .object({
      train: z.number(),
      validation: z.number(),
      test: z.number(),
    })
    .optional(),
  ratioDeltas: z
    .object({
      train: z.number(),
      validation: z.number(),
      test: z.number(),
    })
    .optional(),
});

export type SplitSourceStats = z.infer<typeof SplitSourceStatsSchema>;

/**
 * Dataset Splitter Manifest Schema (split_manifest.json)
 */
export const SplitManifestSchema = z.object({
  corpusVersion: z.string().default('2.0.0'),
  corpusHash: z.string().default(''),
  splitRatios: SplitRatiosSchema,
  achievedRatios: z
    .object({
      train: z.number(),
      validation: z.number(),
      test: z.number(),
    })
    .optional(),
  ratioDeltas: z
    .object({
      train: z.number(),
      validation: z.number(),
      test: z.number(),
    })
    .optional(),
  allocationStrategy: z.string().default('global_weighted_group_allocator'),
  allocationObjective: AllocationObjectiveSchema.default('normalized_squared_error'),
  groupingEnabled: z.boolean().default(true),
  randomSeed: z.number(),
  timestamp: z.string(),
  totalDocumentCount: z.number().int().nonnegative(),
  totalUniqueGroups: z.number().int().nonnegative().optional(),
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
  totalTokensProcessed: z.number().int().nonnegative().optional(),
  totalGroupsProcessed: z.number().int().nonnegative().optional(),
  trainDocuments: z.number().int().nonnegative(),
  validationDocuments: z.number().int().nonnegative(),
  testDocuments: z.number().int().nonnegative(),
  achievedRatios: z
    .object({
      train: z.number(),
      validation: z.number(),
      test: z.number(),
    })
    .optional(),
  sources: z.record(z.string(), SplitSourceStatsSchema).optional(),
  elapsedTimeMs: z.number().nonnegative(),
  warnings: z.array(z.string()),
  errors: z.array(z.string()),
});

export type SplitReport = z.infer<typeof SplitReportSchema>;

export type SplitAssignment = 'train' | 'validation' | 'test';
