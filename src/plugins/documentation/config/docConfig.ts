import { z } from 'zod';

export const DEFAULT_DOC_IGNORED_EXTENSIONS = [
  'pdf',
  'png',
  'jpg',
  'jpeg',
  'gif',
  'bmp',
  'svg',
  'ico',
  'css',
  'js',
  'mjs',
  'cjs',
  'woff',
  'woff2',
  'ttf',
  'eot',
  'zip',
  'tar',
  'gz',
  'rar',
  '7z',
  'exe',
  'msi',
  'pkg',
  'dmg',
  'deb',
  'rpm',
  'apk',
  'iso',
  'xz',
  'dll',
  'so',
  'dylib',
  'mp4',
  'avi',
  'mov',
  'mp3',
  'wav',
  'map',
];

export const DEFAULT_DOC_IGNORED_PATHS = [
  '/search',
  '/login',
  '/signin',
  '/signup',
  '/auth',
  '/logout',
  '/version-selector',
  '/cdn-cgi',
  '/dist',
];

/**
 * Zod Schema for Documentation Crawler Configuration.
 */
export const DocCrawlConfigSchema = z.object({
  seedUrl: z.string().url('A valid seed URL is required'),
  maxDepth: z.number().int().nonnegative().default(5),
  maxPages: z.number().int().positive().default(500),
  concurrency: z.number().int().positive().default(10),
  requestDelayMs: z.number().int().nonnegative().default(50),
  respectRobotsTxt: z.boolean().default(true),
  sameDomainOnly: z.boolean().default(true),
  scopedPathOnly: z.boolean().default(false),
  fresh: z.boolean().default(false),
  retryCount: z.number().int().nonnegative().default(3),
  requestTimeoutMs: z.number().int().positive().default(10000),
  outputDir: z.string().default('output/raw/documentation'),
  cacheDir: z.string().default('.cache/documentation'),
  ignoredExtensions: z.array(z.string()).default(DEFAULT_DOC_IGNORED_EXTENSIONS),
  ignoredPaths: z.array(z.string()).default(DEFAULT_DOC_IGNORED_PATHS),
});

export type DocCrawlConfigInput = z.input<typeof DocCrawlConfigSchema>;
export type DocCrawlConfig = z.infer<typeof DocCrawlConfigSchema>;
