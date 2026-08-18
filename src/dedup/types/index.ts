import { z } from 'zod';

export interface DedupCheckResult {
  isDuplicate: boolean;
  strategyName?: string;
  duplicateOfId?: string;
  signature?: string;
  similarityScore?: number;
}

export interface SourceDedupStats {
  total: number;
  accepted: number;
  rejected: number;
}

export interface DedupReport {
  documentsProcessed: number;
  exactDuplicates: number;
  nearDuplicates: number;
  uniqueDocuments: number;
  removalPercentage: number;
  perStrategyBreakdown: Record<string, number>;
  perSourceBreakdown?: Record<string, SourceDedupStats>;
  durationMs: number;
}

export const DedupReportSchema = z.object({
  documentsProcessed: z.number().nonnegative(),
  exactDuplicates: z.number().nonnegative(),
  nearDuplicates: z.number().nonnegative(),
  uniqueDocuments: z.number().nonnegative(),
  removalPercentage: z.number().nonnegative(),
  perStrategyBreakdown: z.record(z.string(), z.number()),
  perSourceBreakdown: z.record(z.string(), z.object({
    total: z.number().nonnegative(),
    accepted: z.number().nonnegative(),
    rejected: z.number().nonnegative(),
  })).optional(),
  durationMs: z.number().nonnegative(),
});
