import { z } from 'zod';

export const CpRepoRefSchema = z.object({
  owner: z.string(),
  repo: z.string(),
  branch: z.string().default('master'),
  category: z.string().default('Algorithmic Solutions'),
});

export type CpRepoRef = z.infer<typeof CpRepoRefSchema>;

export const CpConfigSchema = z.object({
  targetTokens: z.number().int().positive().default(50000000),
  sources: z.array(z.string()).default(['cses', 'cp-algorithms', 'project-euler', 'github-algorithms']),
  repositories: z.array(CpRepoRefSchema).default([]),
  concurrency: z.number().int().positive().default(4),
  requestTimeoutMs: z.number().int().positive().default(60000),
  outputDir: z.string().default('output/raw/cp'),
  transformedOutputPath: z.string().default('output/transformed/cp.jsonl'),
});

export type CpConfig = z.infer<typeof CpConfigSchema>;
export type CpConfigInput = z.input<typeof CpConfigSchema>;
