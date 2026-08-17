import { z } from 'zod';

export const WikiDumpConfigSchema = z.object({
  dumpUrl: z
    .string()
    .default('https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2'),
  localDumpPath: z.string().default(''),
  targetTokens: z.number().int().positive().default(100000000),
  maxArticles: z.number().int().positive().default(100000),
  shardSize: z.number().int().positive().default(10000),
  minCharLength: z.number().int().positive().default(400),
  filterStemOnly: z.boolean().default(true),
  includeCategories: z.array(z.string()).default([]),
  outputDir: z.string().default('output/raw/wikipedia_dump'),
});

export type WikiDumpConfig = z.infer<typeof WikiDumpConfigSchema>;
export type WikiDumpConfigInput = z.input<typeof WikiDumpConfigSchema>;
