import { z } from 'zod';

/**
 * Zod Schema for File Type Classification.
 */
export const FileTypeSchema = z.enum([
  'source',
  'test',
  'documentation',
  'configuration',
  'example',
  'script',
  'asset',
  'generated',
  'binary',
  'unknown',
]);

export type FileType = z.infer<typeof FileTypeSchema>;

/**
 * Zod Schema for an Extracted File Record.
 * Strictly preserves raw uncleaned file content string without modification.
 */
export const ExtractedFileSchema = z.object({
  path: z.string(),
  language: z.string(),
  extension: z.string(),
  type: FileTypeSchema,
  size: z.number().int().nonnegative(),
  content: z.string(),
});

export type ExtractedFile = z.infer<typeof ExtractedFileSchema>;

/**
 * Zod Schema for Repository Metadata & Architectural Properties.
 */
export const RepoMetadataSchema = z.object({
  name: z.string(),
  owner: z.string(),
  repo: z.string(),
  url: z.string().url(),
  primaryLanguage: z.string().default('Unknown'),
  languages: z.array(z.string()).default([]),
  license: z.string().optional(),
  framework: z.string().optional(),
  packageManager: z.string().optional(),
  buildTool: z.string().optional(),
  testFramework: z.string().optional(),
  projectType: z.string().default('library'),
});

export type RepoMetadata = z.infer<typeof RepoMetadataSchema>;

/**
 * Zod Schema for Extracted Repository Statistics.
 */
export const RepoStatisticsSchema = z.object({
  totalFiles: z.number().int().nonnegative(),
  sourceFiles: z.number().int().nonnegative(),
  testFiles: z.number().int().nonnegative(),
  configFiles: z.number().int().nonnegative(),
  docFiles: z.number().int().nonnegative(),
  exampleFiles: z.number().int().nonnegative(),
  scriptFiles: z.number().int().nonnegative(),
  assetFiles: z.number().int().nonnegative(),
  generatedFiles: z.number().int().nonnegative(),
  binaryFiles: z.number().int().nonnegative(),
  unknownFiles: z.number().int().nonnegative(),
  totalSizeBytes: z.number().int().nonnegative(),
});

export type RepoStatistics = z.infer<typeof RepoStatisticsSchema>;

/**
 * Zod Schema for the final Extracted Repository Dataset.
 * Exported to output/extracted/github/{owner}_{repo}.json.
 */
export const ExtractedRepoDatasetSchema = z.object({
  repository: RepoMetadataSchema,
  statistics: RepoStatisticsSchema,
  files: z.array(ExtractedFileSchema),
  extractedAt: z.string(),
});

export type ExtractedRepoDataset = z.infer<typeof ExtractedRepoDatasetSchema>;
