import { z } from 'zod';

/**
 * Zod Schema for Section Classification Types.
 */
export const SectionTypeSchema = z.enum([
  'heading',
  'paragraph',
  'api-reference',
  'example',
  'tutorial',
  'warning',
  'tip',
  'callout',
  'navigation',
  'footer',
  'sidebar',
]);

export type SectionType = z.infer<typeof SectionTypeSchema>;

/**
 * Zod Schema for Documentation Page Info.
 */
export const DocPageSchema = z.object({
  url: z.string(),
  title: z.string(),
  language: z.string().default('en'),
  siteName: z.string().optional(),
});

export type DocPage = z.infer<typeof DocPageSchema>;

/**
 * Zod Schema for an Extracted Documentation Section.
 * Strictly preserves raw uncleaned html and text content strings.
 */
export const DocSectionSchema = z.object({
  id: z.string(),
  type: SectionTypeSchema,
  level: z.number().int().min(1).max(6).optional(),
  title: z.string().optional(),
  html: z.string(),
  text: z.string(),
});

export type DocSection = z.infer<typeof DocSectionSchema>;

/**
 * Zod Schema for Extracted Code Blocks.
 */
export const DocCodeBlockSchema = z.object({
  language: z.string(),
  code: z.string(),
  html: z.string(),
});

export type DocCodeBlock = z.infer<typeof DocCodeBlockSchema>;

/**
 * Zod Schema for Extracted HTML Tables.
 */
export const DocTableSchema = z.object({
  headers: z.array(z.string()),
  rows: z.array(z.array(z.string())),
  html: z.string(),
});

export type DocTable = z.infer<typeof DocTableSchema>;

/**
 * Zod Schema for Extracted Hyperlinks.
 */
export const DocLinkSchema = z.object({
  text: z.string(),
  href: z.string(),
  isInternal: z.boolean(),
});

export type DocLink = z.infer<typeof DocLinkSchema>;

/**
 * Zod Schema for Extraction Metrics Metadata.
 */
export const DocMetadataSchema = z.object({
  extractedAt: z.string(),
  totalSections: z.number().int().nonnegative(),
  totalCodeBlocks: z.number().int().nonnegative(),
  totalTables: z.number().int().nonnegative(),
  totalLinks: z.number().int().nonnegative(),
});

export type DocMetadata = z.infer<typeof DocMetadataSchema>;

/**
 * Zod Schema for the complete Extracted Documentation Dataset.
 * Saved to output/extracted/documentation/{slug}.json.
 */
export const ExtractedDocDatasetSchema = z.object({
  page: DocPageSchema,
  sections: z.array(DocSectionSchema),
  codeBlocks: z.array(DocCodeBlockSchema),
  tables: z.array(DocTableSchema),
  links: z.array(DocLinkSchema),
  metadata: DocMetadataSchema,
});

export type ExtractedDocDataset = z.infer<typeof ExtractedDocDatasetSchema>;
