import { z } from 'zod';

/**
 * Zod Schema for Stack Overflow Collector Configuration.
 */
export const StackOverflowConfigSchema = z.object({
  tags: z.array(z.string().min(1)).min(1, 'At least one Stack Overflow tag is required'),
  maxQuestions: z.number().int().positive().default(1000),
  pageSize: z.number().int().min(1).max(100).default(100),
  minScore: z.number().int().default(0),
  acceptedAnswersOnly: z.boolean().default(false),
  sort: z.enum(['votes', 'creation', 'activity', 'hot', 'week', 'month']).default('votes'),
  fresh: z.boolean().default(false),
  requestDelayMs: z.number().int().nonnegative().default(250),
  outputDir: z.string().default('output/raw/stackoverflow'),
  cacheDir: z.string().default('.cache/stackoverflow'),
  stackExchangeKey: z.string().optional(),
  retryCount: z.number().int().nonnegative().default(3),
  requestTimeoutMs: z.number().int().positive().default(10000),
});

export type StackOverflowConfig = z.infer<typeof StackOverflowConfigSchema>;
export type StackOverflowConfigInput = z.input<typeof StackOverflowConfigSchema>;
