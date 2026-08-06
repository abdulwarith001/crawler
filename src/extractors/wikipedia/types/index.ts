import { z } from 'zod';

/**
 * Zod Schema for Semantic Block Classification Categories (10 Types).
 */
export const BlockTypeSchema = z.enum([
  'summary',
  'heading',
  'paragraph',
  'table',
  'infobox',
  'reference',
  'category',
  'image',
  'navigation',
  'footer',
]);

export type BlockType = z.infer<typeof BlockTypeSchema>;

/**
 * Zod Schema for Wikipedia Article Core Info.
 */
export const WikiArticleSchema = z.object({
  pageId: z.number().int().optional(),
  title: z.string(),
  url: z.string(),
  language: z.string().default('en'),
});

export type WikiArticle = z.infer<typeof WikiArticleSchema>;

/**
 * Zod Schema for Lead Section Summary.
 */
export const WikiSummarySchema = z.object({
  text: z.string(),
  html: z.string(),
});

export type WikiSummary = z.infer<typeof WikiSummarySchema>;

/**
 * Zod Schema for Semantic Sections & Content Blocks.
 */
export const WikiSectionSchema = z.object({
  id: z.string(),
  type: BlockTypeSchema,
  title: z.string().optional(),
  level: z.number().int().min(1).max(6).optional(),
  html: z.string(),
  text: z.string(),
});

export type WikiSection = z.infer<typeof WikiSectionSchema>;

/**
 * Zod Schema for Infobox Metadata Table.
 */
export const WikiInfoboxSchema = z.object({
  title: z.string().optional(),
  data: z.record(z.string()),
  html: z.string(),
});

export type WikiInfobox = z.infer<typeof WikiInfoboxSchema>;

/**
 * Zod Schema for Data Tables.
 */
export const WikiTableSchema = z.object({
  headers: z.array(z.string()),
  rows: z.array(z.array(z.string())),
  html: z.string(),
});

export type WikiTable = z.infer<typeof WikiTableSchema>;

/**
 * Zod Schema for Footnote Citations / References.
 */
export const WikiReferenceSchema = z.object({
  id: z.string(),
  num: z.number().int().optional(),
  text: z.string(),
  url: z.string().optional(),
});

export type WikiReference = z.infer<typeof WikiReferenceSchema>;

/**
 * Zod Schema for Extraction Metrics Metadata.
 */
export const WikiMetadataSchema = z.object({
  extractedAt: z.string(),
  totalSections: z.number().int().nonnegative(),
  totalTables: z.number().int().nonnegative(),
  totalReferences: z.number().int().nonnegative(),
  totalCategories: z.number().int().nonnegative(),
});

export type WikiMetadata = z.infer<typeof WikiMetadataSchema>;

/**
 * Zod Schema for complete Extracted Wikipedia Dataset.
 * Saved to output/extracted/wikipedia/{slug}.json.
 */
export const ExtractedWikiDatasetSchema = z.object({
  article: WikiArticleSchema,
  summary: WikiSummarySchema,
  sections: z.array(WikiSectionSchema),
  infobox: WikiInfoboxSchema.optional(),
  tables: z.array(WikiTableSchema),
  references: z.array(WikiReferenceSchema),
  categories: z.array(z.string()),
  metadata: WikiMetadataSchema,
});

export type ExtractedWikiDataset = z.infer<typeof ExtractedWikiDatasetSchema>;
