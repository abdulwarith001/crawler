import { z } from 'zod';

export const SFTMessageSchema = z.object({
  role: z.enum(['system', 'user', 'assistant']),
  content: z.string().min(1),
});

export type SFTMessage = z.infer<typeof SFTMessageSchema>;

export const SFTSampleSchema = z.object({
  id: z.string().min(1),
  source: z.string().min(1),
  messages: z.array(SFTMessageSchema).min(2),
  metadata: z.record(z.any()).optional(),
});

export type SFTSample = z.infer<typeof SFTSampleSchema>;

export interface SourceConfig {
  enabled: boolean;
  percentage: number;
  tags?: string[];
  maxQuestionsPerTag?: number;
  minScore?: number;
  acceptedAnswersOnly?: boolean;
  repositories?: string[];
  contentTypes?: string[];
  state?: string;
  labels?: string[];
  minComments?: number;
  [key: string]: any;
}

export interface SFTDedupConfig {
  enabled: boolean;
  exactDeduplication?: boolean;
  normalizedDeduplication?: boolean;
  semanticDeduplication?: boolean;
  similarityThreshold?: number;
}

export interface SFTDataPipelineConfig {
  targetExamples: number;
  preparedOutputPath: string;
  seed: number;
  deduplication?: SFTDedupConfig;
  sources: Record<string, SourceConfig>;
}

export interface DedupReviewRecord {
  duplicateType: 'exact' | 'normalized' | 'semantic';
  duplicateOf: string;
  similarity?: number;
  clusterId?: string;
  sampleA: { id: string; source: string; question: string };
  sampleB: { id: string; source: string; question: string };
  selectedRepresentative: string;
  selectionReason: string;
}

export interface SFTDedupReport {
  totalCandidates: number;
  exactDuplicates: number;
  normalizedDuplicates: number;
  semanticDuplicates: number;
  uniqueExamples: number;
  duplicateRate: number;
  semanticClusters: number;
  largestDuplicateCluster: number;
  sourceStats: Record<string, { candidates: number; removed: number; retained: number }>;
  crossSourceDuplicates: number;
}

export interface SFTExporterOptions extends Partial<SFTDataPipelineConfig> {
  configPath?: string;
  rawOutputDir?: string;
  curatedOutputDir?: string;
}

export interface SFTFilterOptions {
  minAnswerScore?: number;
  acceptedAnswersOnly?: boolean;
  minQuestionLength?: number;
  minAnswerLength?: number;
}

export interface SFTStats {
  totalCollected: number;
  totalRejected: number;
  totalAccepted: number;
  exactDuplicatesRemoved: number;
  normalizedDuplicatesRemoved: number;
  acceptedAnswerCount: number;
  acceptedAnswerPercentage: number;
  avgQuestionLength: number;
  avgAnswerLength: number;
  tagDistribution: Record<string, number>;
  sourceBalancing?: {
    configuredTargets: Record<string, number>;
    finalCounts: Record<string, number>;
    finalPercentages: Record<string, number>;
    availableCandidates: Record<string, number>;
  };
}
