import { z } from 'zod';

/**
 * Zod Schema for Universal Corpus Metadata.
 * Preserves all rich domain metadata without loss.
 */
export const CorpusMetadataSchema = z
  .object({
    url: z.string().optional(),
    author: z.string().optional(),
    tags: z.array(z.string()).optional(),
    repository: z.string().optional(),
    stars: z.number().optional(),
    topic: z.string().optional(),
    createdAt: z.string().optional(),
    updatedAt: z.string().optional(),
    license: z.string().optional(),
    revision: z.string().optional(),
    category: z.string().optional(),
  })
  .passthrough();

export type CorpusMetadata = z.infer<typeof CorpusMetadataSchema>;

/**
 * Zod Schema & Interface for Universal Corpus Document.
 * Target Output: output/corpus/corpus.jsonl
 */
export const CorpusDocumentSchema = z.object({
  id: z.string(),
  source: z.string(),
  plugin: z.string().optional(),
  title: z.string().optional(),
  language: z.string().optional(),
  text: z.string(),
  metadata: CorpusMetadataSchema.default({}),
});

export type CorpusDocument = z.infer<typeof CorpusDocumentSchema>;
