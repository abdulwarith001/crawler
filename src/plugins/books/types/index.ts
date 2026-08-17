import { z } from 'zod';

export const BookFormatSchema = z.enum(['txt', 'epub', 'html', 'md', 'pdf']);
export type BookFormat = z.infer<typeof BookFormatSchema>;

export const BookSourceTypeSchema = z.enum(['remote', 'local']);
export type BookSourceType = z.infer<typeof BookSourceTypeSchema>;

/**
 * Provenance and Ingestion Metadata.
 * Tracks source origin, timestamps, and the raw unparsed file hash.
 */
export const BookSourceMetadataSchema = z.object({
  sourceType: BookSourceTypeSchema,
  sourceUrl: z.string().optional(),
  sourcePath: z.string().optional(),
  retrievedAt: z.string(),
  rawSha256: z.string(),
  fileSizeBytes: z.number().int().nonnegative(),
  format: BookFormatSchema,
  originalFileName: z.string(),
  cleanerHint: z.string().optional(),
  bundleInfo: z
    .object({
      bundleId: z.string(),
      masterTitle: z.string(),
      author: z.string().optional(),
      volumeIndex: z.number(),
      volumeLabel: z.string().optional(),
      totalVolumes: z.number(),
    })
    .optional(),
  license: z
    .object({
      name: z.string().optional(),
      url: z.string().optional(),
    })
    .optional(),
});
export type BookSourceMetadata = z.infer<typeof BookSourceMetadataSchema>;

/**
 * Metadata recorded for each ingested raw book file.
 */
export const RawBookRecordSchema = z.object({
  id: z.string(),
  format: BookFormatSchema,
  rawFilePath: z.string(),
  provenance: BookSourceMetadataSchema,
});
export type RawBookRecord = z.infer<typeof RawBookRecordSchema>;

/**
 * Single chapter or section representation within a book.
 */
export const BookChapterSchema = z.object({
  title: z.string().optional(),
  content: z.string(),
});
export type BookChapter = z.infer<typeof BookChapterSchema>;

/**
 * Extracted book content metadata.
 */
export const BookMetadataSchema = z.object({
  title: z.string().optional(),
  author: z.string().optional(),
  language: z.string().optional(),
  format: BookFormatSchema,
  contentSha256: z.string(),
});
export type BookMetadata = z.infer<typeof BookMetadataSchema>;

/**
 * Canonical extracted book document representation.
 * Preserves the entire book as one logical document with ordered chapters.
 */
export const ExtractedBookSchema = z.object({
  id: z.string(),
  type: z.literal('book'),
  metadata: BookMetadataSchema,
  chapters: z.array(BookChapterSchema),
  fullText: z.string(),
  provenance: BookSourceMetadataSchema,
  extractedAt: z.string(),
});
export type ExtractedBook = z.infer<typeof ExtractedBookSchema>;

/**
 * Final Transformed Book Record Schema for JSONL export.
 */
export const TransformedBookDocumentSchema = z.object({
  id: z.string(),
  type: z.literal('book'),
  title: z.string(),
  author: z.string().optional(),
  language: z.string().optional(),
  format: BookFormatSchema,
  fullText: z.string(),
  metadata: z.object({
    rawSha256: z.string(),
    contentSha256: z.string(),
    estimatedTokens: z.number().int().nonnegative(),
    chapterCount: z.number().int().nonnegative(),
    wordCount: z.number().int().nonnegative(),
    characterCount: z.number().int().nonnegative(),
    sourceType: BookSourceTypeSchema,
    sourceUrl: z.string().optional(),
    sourcePath: z.string().optional(),
    retrievedAt: z.string(),
  }),
});
export type TransformedBookDocument = z.infer<typeof TransformedBookDocumentSchema>;

/**
 * Multi-volume book definition schema.
 */
export const MultiVolumeBookEntrySchema = z.object({
  title: z.string(),
  author: z.string().optional(),
  volumes: z.array(
    z.union([
      z.string(),
      z.object({
        volume: z.union([z.number(), z.string()]).optional(),
        title: z.string().optional(),
        url: z.string(),
      }),
    ])
  ),
});
export type MultiVolumeBookEntry = z.infer<typeof MultiVolumeBookEntrySchema>;

export const RemoteLinkEntrySchema = z.union([z.string(), MultiVolumeBookEntrySchema]);
export type RemoteLinkEntry = z.infer<typeof RemoteLinkEntrySchema>;

/**
 * Configuration schema for Books Collector.
 */
export const BooksConfigSchema = z.object({
  remoteLinks: z.array(RemoteLinkEntrySchema).default([]),
  localSources: z.array(z.string()).default([]),
  concurrency: z.number().int().positive().default(4),
  requestDelayMs: z.number().int().nonnegative().default(1000),
  requestTimeoutMs: z.number().int().positive().default(30000),
  retryCount: z.number().int().nonnegative().default(3),
  outputDir: z.string().default('output/raw/books'),
});
export type BooksConfig = z.infer<typeof BooksConfigSchema>;

