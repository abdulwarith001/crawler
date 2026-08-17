import { z } from 'zod';

export const DEFAULT_IGNORED_DIRECTORIES = [
  'node_modules',
  'vendor',
  'dist',
  'build',
  'target',
  '.git',
  '.github',
  '.next',
  'coverage',
  'bin',
  'obj',
  '__pycache__',
  '.venv',
  'venv',
  'out',
];

export const DEFAULT_IGNORED_EXTENSIONS = [
  'png',
  'jpg',
  'jpeg',
  'gif',
  'bmp',
  'ico',
  'pdf',
  'zip',
  'tar',
  'gz',
  'rar',
  '7z',
  'exe',
  'dll',
  'so',
  'dylib',
  'mp4',
  'avi',
  'mov',
  'mp3',
  'wav',
  'ttf',
  'woff',
  'woff2',
  'eot',
  'lock',
  'min.js',
  'min.css',
  'map',
  'pyc',
  'o',
  'a',
  'class',
];

export const DEFAULT_SUPPORTED_LANGUAGES = [
  'JavaScript',
  'TypeScript',
  'Python',
  'Go',
  'Rust',
  'Java',
  'Kotlin',
  'Swift',
  'C',
  'C++',
  'C#',
  'PHP',
  'Ruby',
  'Scala',
  'Shell',
  'HTML',
  'CSS',
  'Markdown',
  'JSON',
  'YAML',
  'XML',
  'SQL',
];

/**
 * Zod Schema for GitHub Collector Configuration options.
 */
export const CollectorConfigSchema = z.object({
  githubToken: z.string().optional(),
  cacheDir: z.string().default('.cache/github'),
  outputDir: z.string().default('output/raw/github'),
  maxFileSizeBytes: z.number().int().positive().default(2 * 1024 * 1024), // 2 MB
  allowedLanguages: z.array(z.string()).default(DEFAULT_SUPPORTED_LANGUAGES),
  ignoredDirectories: z.array(z.string()).default(DEFAULT_IGNORED_DIRECTORIES),
  ignoredExtensions: z.array(z.string()).default(DEFAULT_IGNORED_EXTENSIONS),
  requestTimeoutMs: z.number().int().positive().default(10000),
  retryCount: z.number().int().nonnegative().default(3),
  concurrency: z.number().int().positive().default(5),

  // --- New: Download strategy ---
  downloadStrategy: z.enum(['api', 'git', 'tarball']).default('api'),
  cloneDepth: z.number().int().positive().default(1),
  updateRepositories: z.boolean().default(true),
  forceRefresh: z.boolean().default(false),
  cleanupRepositoryAfterProcessing: z.boolean().default(true),

  // --- New: Concurrency knobs ---
  parallelDownloads: z.number().int().positive().default(3),
  parallelReaders: z.number().int().positive().default(10),
  parallelScanners: z.number().int().positive().default(5),

  // --- New: Extended filtering ---
  includedDirectories: z.array(z.string()).default([]),
  includedExtensions: z.array(z.string()).default([]),
  excludedGlobs: z.array(z.string()).default([]),
  excludedRegex: z.array(z.string()).default([]),
  skipBinaryFiles: z.boolean().default(true),
  respectGitIgnore: z.boolean().default(false),

  // --- New: Repository limits ---
  maxRepositorySizeMB: z.number().positive().optional(),
  cacheDirectory: z.string().default('.cache/github/repos'),
});

export type CollectorConfigInput = z.input<typeof CollectorConfigSchema>;
export type CollectorConfig = z.infer<typeof CollectorConfigSchema>;
