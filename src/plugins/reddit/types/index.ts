import { z } from 'zod';

export const RedditQualityConfigSchema = z.object({
  minCompositeQualityScore: z.number().min(0).max(1).default(0.50),
  minBodyLengthChars: z.number().int().nonnegative().default(60),
  maxLinkDensity: z.number().min(0).max(1).default(0.35),
  minVocabularyDiversity: z.number().min(0).max(1).default(0.30),
  weightSubstance: z.number().min(0).max(1).default(0.40),
  weightLanguageFluency: z.number().min(0).max(1).default(0.25),
  weightInformationDensity: z.number().min(0).max(1).default(0.20),
  weightStructure: z.number().min(0).max(1).default(0.10),
  weightSocialScore: z.number().min(0).max(1).default(0.05),
}).default({});

export const RedditConfigSchema = z.object({
  subreddits: z.array(z.string()).min(1),
  qualityThresholds: RedditQualityConfigSchema,
  minBodyLengthChars: z.number().int().nonnegative().default(60),
  maxItemsPerSubreddit: z.number().int().positive().default(2500),
  concurrency: z.number().int().positive().default(4),
  requestDelayMs: z.number().int().nonnegative().default(50),
  requestTimeoutMs: z.number().int().positive().default(15000),
  outputDir: z.string().default('output/raw/reddit'),
});

export type RedditConfig = z.infer<typeof RedditConfigSchema>;
export type RedditQualityConfig = z.infer<typeof RedditQualityConfigSchema>;

export interface RedditQualityBreakdown {
  compositeScore: number;
  substanceScore: number;
  languageFluencyScore: number;
  informationDensityScore: number;
  structureScore: number;
  socialScore: number;
  linkDensity: number;
  vocabularyDiversity: number;
  passed: boolean;
  rejectReason?: string;
}

export interface RawRedditSubmission {
  id: string;
  subreddit: string;
  title: string;
  body: string;
  author?: string;
  score?: number;
  numComments?: number;
  url?: string;
  comments?: Array<{
    id: string;
    author?: string;
    body: string;
    score?: number;
  }>;
  collectedAt: string;
  sourceDataset?: string;
}

export interface SubredditCollectionResult {
  subreddit: string;
  totalCollected: number;
  filePath: string;
}
