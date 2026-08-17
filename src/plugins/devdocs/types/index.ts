import { z } from 'zod';

export const DevDocsManifestEntrySchema = z
  .object({
    name: z.string(),
    slug: z.string(),
    type: z.string().nullable().optional(),
    links: z
      .object({
        home: z.string().nullable().optional(),
        code: z.string().nullable().optional(),
      })
      .nullable()
      .optional(),
    version: z.string().nullable().optional(),
    release: z.string().nullable().optional(),
    mtime: z.number().nullable().optional(),
    db_size: z.number().nullable().optional(),
    attribution: z.string().nullable().optional(),
    alias: z.string().nullable().optional(),
  })
  .passthrough();

export type DevDocsManifestEntry = z.infer<typeof DevDocsManifestEntrySchema>;

export const RawDevDocsPageSchema = z.object({
  path: z.string(),
  html: z.string(),
  title: z.string().nullable().optional(),
  type: z.string().nullable().optional(),
});

export type RawDevDocsPage = z.infer<typeof RawDevDocsPageSchema>;

export const RawDevDocsDatasetSchema = z.object({
  slug: z.string(),
  name: z.string(),
  type: z.string().nullable().optional(),
  version: z.string().nullable().optional(),
  release: z.string().nullable().optional(),
  mtime: z.number().nullable().optional(),
  attribution: z.string().nullable().optional(),
  homeUrl: z.string().nullable().optional(),
  sourceCodeUrl: z.string().nullable().optional(),
  crawledAt: z.string(),
  totalArticles: z.number(),
  entries: z.array(RawDevDocsPageSchema),
});

export type RawDevDocsDataset = z.infer<typeof RawDevDocsDatasetSchema>;
