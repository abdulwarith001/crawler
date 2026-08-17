import { z } from 'zod';

export const CommonCrawlQualityConfigSchema = z.object({
  minQualityScore: z.number().min(0).max(1).default(0.45),
  minDocLengthChars: z.number().int().positive().default(250),
  maxDocLengthChars: z.number().int().positive().default(100000),
  maxLinkDensity: z.number().min(0).max(1).default(0.35),
  maxRepetitionRatio: z.number().min(0).max(1).default(0.35),
  maxBoilerplateRatio: z.number().min(0).max(1).default(0.30),
  requireEnglish: z.boolean().default(true),
  minEnglishStopwordRatio: z.number().min(0).max(1).default(0.12),
}).default({});

export const CommonCrawlConfigSchema = z.object({
  crawlId: z.string().default('CC-MAIN-2024-51'),
  targetTokens: z.number().int().positive().default(500000000),
  maxWetFiles: z.number().int().positive().default(25),
  concurrency: z.number().int().positive().default(16),
  qualityThresholds: CommonCrawlQualityConfigSchema,
  documentsPerShard: z.number().int().positive().default(25000),
  maxShardSizeMB: z.number().int().positive().default(250),
  requestTimeoutMs: z.number().int().positive().default(30000),
  outputDir: z.string().default('output/raw/commoncrawl'),
});

export type CommonCrawlConfig = z.infer<typeof CommonCrawlConfigSchema>;
export type CommonCrawlQualityConfig = z.infer<typeof CommonCrawlQualityConfigSchema>;

export interface CommonCrawlQualityBreakdown {
  qualityScore: number;
  languageScore: number;
  informationDensityScore: number;
  structuralScore: number;
  contentLengthScore: number;
  uniquenessScore: number;
  naturalLanguageScore: number;
  linkDensity: number;
  repetitionRatio: number;
  boilerplateRatio: number;
  passed: boolean;
  rejectReason?: string;
}

export interface RawWarcRecord {
  warcType: string;
  targetUri: string;
  warcDate: string;
  recordId: string;
  contentLength: number;
  payload: string;
}

export interface RetainedCommonCrawlDocument {
  id: string;
  url: string;
  title: string;
  text: string;
  textHash: string;
  qualityScore: number;
  source: 'commoncrawl';
  crawlId: string;
  metadata: {
    crawledAt: string;
    charCount: number;
    wordCount: number;
    estimatedTokens: number;
    shardFile: string;
  };
}

export interface CommonCrawlCheckpoint {
  crawlId: string;
  lastUpdated: string;
  completedWetFiles: string[];
  totalRecordsProcessed: number;
  totalDocsRetained: number;
  totalDocsRejected: number;
  totalEstimatedTokens: number;
  currentShardIndex: number;
}
