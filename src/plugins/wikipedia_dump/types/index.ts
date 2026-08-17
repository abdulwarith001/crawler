import { z } from 'zod';

export const RawWikiXmlPageSchema = z.object({
  id: z.string(),
  title: z.string(),
  namespace: z.number(),
  isRedirect: z.boolean(),
  wikitext: z.string(),
  timestamp: z.string().optional(),
});

export type RawWikiXmlPage = z.infer<typeof RawWikiXmlPageSchema>;

export const WikiDumpMetadataSchema = z.object({
  articleId: z.string(),
  title: z.string(),
  charCount: z.number(),
  wordCount: z.number(),
  estimatedTokens: z.number(),
  categories: z.array(z.string()).default([]),
  timestamp: z.string().optional(),
  shardFile: z.string().optional(),
});

export type WikiDumpMetadata = z.infer<typeof WikiDumpMetadataSchema>;

export const WikiDumpArticleSchema = z.object({
  id: z.string(),
  source: z.literal('wikipedia_dump'),
  plugin: z.literal('wikipedia'),
  title: z.string(),
  url: z.string(),
  language: z.literal('English'),
  text: z.string(),
  metadata: WikiDumpMetadataSchema,
});

export type WikiDumpArticle = z.infer<typeof WikiDumpArticleSchema>;
