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
  totalTokens: number;
  acceptedTokens: number;
  rejectedTokens: number;
}

export interface DedupReport {
  documentsProcessed: number;
  exactDuplicates: number;
  nearDuplicates: number;
  uniqueDocuments: number;
  totalTokensProcessed: number;
  totalTokensAccepted: number;
  totalTokensRejected: number;
  removalPercentage: number;
  perStrategyBreakdown: Record<string, number>;
  perSourceBreakdown?: Record<string, SourceDedupStats>;
  peakThroughputDocsPerSec?: number;
  tailThroughputDocsPerSec?: number;
  tailEfficiencyPercentage?: number;
  durationMs: number;
  generatedAt?: string;
}

export const DedupReportSchema = z.object({
  documentsProcessed: z.number().nonnegative(),
  exactDuplicates: z.number().nonnegative(),
  nearDuplicates: z.number().nonnegative(),
  uniqueDocuments: z.number().nonnegative(),
  totalTokensProcessed: z.number().nonnegative().optional(),
  totalTokensAccepted: z.number().nonnegative().optional(),
  totalTokensRejected: z.number().nonnegative().optional(),
  removalPercentage: z.number().nonnegative(),
  perStrategyBreakdown: z.record(z.string(), z.number()),
  perSourceBreakdown: z.record(z.string(), z.object({
    total: z.number().nonnegative(),
    accepted: z.number().nonnegative(),
    rejected: z.number().nonnegative(),
    totalTokens: z.number().nonnegative().optional(),
    acceptedTokens: z.number().nonnegative().optional(),
    rejectedTokens: z.number().nonnegative().optional(),
  })).optional(),
  peakThroughputDocsPerSec: z.number().nonnegative().optional(),
  tailThroughputDocsPerSec: z.number().nonnegative().optional(),
  tailEfficiencyPercentage: z.number().nonnegative().optional(),
  durationMs: z.number().nonnegative(),
  generatedAt: z.string().optional(),
});

export interface DuplicateAuditRecord {
  documentId: string;
  canonicalDocumentId: string;
  source: string;
  strategy: string;
  similarityScore: number;
  action: 'excluded';
}

export const DuplicateAuditRecordSchema = z.object({
  documentId: z.string(),
  canonicalDocumentId: z.string(),
  source: z.string(),
  strategy: z.string(),
  similarityScore: z.number(),
  action: z.literal('excluded'),
});
