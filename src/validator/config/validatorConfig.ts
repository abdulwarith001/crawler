import { z } from 'zod';

/**
 * Zod Schema for Universal Validator Configuration.
 */
export const ValidatorConfigSchema = z.object({
  minDocumentLength: z.number().int().nonnegative().default(20),
  maxDocumentLength: z.number().int().positive().default(2_000_000),
  allowedLanguages: z
    .array(z.string())
    .default([
      'typescript',
      'javascript',
      'python',
      'go',
      'rust',
      'java',
      'c#',
      'c++',
      'html',
      'css',
      'json',
      'markdown',
      'yaml',
      'bash',
    ]),
  minStackScore: z.number().int().default(-5),
  strictMode: z.boolean().default(false),
  reportOutputPath: z.string().default('output/validated/validation-report.json'),
});

export type ValidatorConfig = z.infer<typeof ValidatorConfigSchema>;
export type ValidatorConfigInput = z.input<typeof ValidatorConfigSchema>;
