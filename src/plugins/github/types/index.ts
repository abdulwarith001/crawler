import { z } from 'zod';

/**
 * Zod Schema and TypeScript type for a normalized Repository Reference.
 */
export const RepositoryRefSchema = z.object({
  owner: z.string().min(1, 'Repository owner is required'),
  repo: z.string().min(1, 'Repository name is required'),
});

export type RepositoryRef = z.infer<typeof RepositoryRefSchema>;

/**
 * Zod Schema for a raw downloaded source file.
 */
export const RawFileSchema = z.object({
  path: z.string().min(1),
  language: z.string(),
  content: z.string(),
  sizeBytes: z.number().int().nonnegative(),
});

export type RawFile = z.infer<typeof RawFileSchema>;

/**
 * Zod Schema for rich repository metadata captured during collection.
 */
export const RawRepositoryMetadataSchema = z.object({
  repository: z.string(),
  owner: z.string(),
  branch: z.string(),
  commitSha: z.string(),
  license: z.string().nullable().optional(),
  stars: z.number().int().nonnegative().default(0),
  forks: z.number().int().nonnegative().default(0),
  primaryLanguage: z.string().nullable().optional(),
  topics: z.array(z.string()).default([]),
  description: z.string().nullable().optional(),
  // --- New optional metadata fields ---
  repositorySize: z.number().int().nonnegative().optional(),
  lastUpdated: z.string().optional(),
  openIssues: z.number().int().nonnegative().optional(),
});

export type RawRepositoryMetadata = z.infer<typeof RawRepositoryMetadataSchema>;

/**
 * Zod Schema for the final collected Raw Repository Dataset object.
 */
export const RawRepositoryDatasetSchema = RawRepositoryMetadataSchema.extend({
  files: z.array(RawFileSchema),
});

export type RawRepositoryDataset = z.infer<typeof RawRepositoryDatasetSchema>;
