import { z } from 'zod';

export const RepositoryCandidateSchema = z.object({
  repository: z.string(), // "owner/repo"
  owner: z.string(),
  name: z.string(),
  description: z.string().optional().default(''),
  language: z.string().default('Unknown'),
  stars: z.number().int().nonnegative().default(0),
  forks: z.number().int().nonnegative().default(0),
  isFork: z.boolean().default(false),
  isArchived: z.boolean().default(false),
  license: z.string().optional().default('Unknown'),
  topics: z.array(z.string()).default([]),
  updatedAt: z.string().optional(),
  createdAt: z.string().optional(),
  sizeKb: z.number().nonnegative().default(0),
  score: z.number().min(0).max(1).default(0),
  estimatedCodeTokens: z.number().int().nonnegative().default(0),
  rejectionReason: z.string().optional(),
});

export type RepositoryCandidate = z.infer<typeof RepositoryCandidateSchema>;

export const GitHubDiscoveryConfigSchema = z.object({
  targetTotalTokens: z.number().int().positive().default(1000000000),
  minRepositoryScore: z.number().min(0).max(1).default(0.50),
  languageBudgets: z.record(z.string(), z.number()).default({
    JavaScript: 100000000,
    TypeScript: 100000000,
    Python: 150000000,
    'C++': 100000000,
    C: 50000000,
    Rust: 100000000,
    Go: 100000000,
    Java: 80000000,
    CSharp: 60000000,
    Kotlin: 50000000,
    Swift: 50000000,
    SQL: 30000000,
    Shell: 30000000,
  }),
  minStarsPerLanguage: z.record(z.string(), z.number()).default({
    Python: 100,
    TypeScript: 100,
    JavaScript: 100,
    Rust: 50,
    Go: 50,
    'C++': 50,
    C: 50,
    Java: 100,
    CSharp: 100,
    Kotlin: 50,
    Swift: 50,
    CUDA: 20,
  }),
  maxPagesPerQuery: z.number().int().nonnegative().default(5),
  outputDir: z.string().default('output/github'),
});

export type GitHubDiscoveryConfig = z.infer<typeof GitHubDiscoveryConfigSchema>;
