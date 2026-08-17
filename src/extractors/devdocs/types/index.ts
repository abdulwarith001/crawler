import { z } from 'zod';

export const ExtractedDevDocsCodeBlockSchema = z.object({
  language: z.string(),
  code: z.string(),
});

export type ExtractedDevDocsCodeBlock = z.infer<typeof ExtractedDevDocsCodeBlockSchema>;

export const ExtractedDevDocsArticleSchema = z.object({
  slug: z.string(),
  path: z.string(),
  title: z.string(),
  type: z.string().optional(),
  markdown: z.string(),
  headings: z.array(z.string()).default([]),
  codeBlocks: z.array(ExtractedDevDocsCodeBlockSchema).default([]),
  tables: z.array(z.string()).default([]),
  callouts: z.array(z.string()).default([]),
  tokenEstimate: z.number(),
});

export type ExtractedDevDocsArticle = z.infer<typeof ExtractedDevDocsArticleSchema>;

export const ExtractedDevDocsDatasetSchema = z.object({
  slug: z.string(),
  name: z.string(),
  type: z.string().nullable().optional(),
  version: z.string().nullable().optional(),
  release: z.string().nullable().optional(),
  mtime: z.number().nullable().optional(),
  attribution: z.string().nullable().optional(),
  homeUrl: z.string().nullable().optional(),
  sourceCodeUrl: z.string().nullable().optional(),
  totalArticles: z.number(),
  articles: z.array(ExtractedDevDocsArticleSchema),
});

export type ExtractedDevDocsDataset = z.infer<typeof ExtractedDevDocsDatasetSchema>;
