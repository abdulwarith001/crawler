import { z } from 'zod';

export const RawCpProblemSchema = z.object({
  id: z.string(),
  source: z.enum(['cses', 'cp-algorithms', 'project-euler']),
  title: z.string(),
  category: z.string(),
  url: z.string(),
  description: z.string(),
  inputSpecification: z.string().optional(),
  outputSpecification: z.string().optional(),
  constraints: z.array(z.string()).default([]),
  timeLimit: z.string().optional(),
  memoryLimit: z.string().optional(),
  sampleTests: z
    .array(
      z.object({
        input: z.string(),
        output: z.string(),
        explanation: z.string().optional(),
      })
    )
    .default([]),
  hints: z.array(z.string()).default([]),
  solutionEditorial: z.string().optional(),
  timeComplexity: z.string().optional(),
  spaceComplexity: z.string().optional(),
  codeSnippets: z
    .array(
      z.object({
        language: z.string(),
        code: z.string(),
      })
    )
    .default([]),
  tags: z.array(z.string()).default([]),
  crawledAt: z.string().default(() => new Date().toISOString()),
});

export type RawCpProblem = z.infer<typeof RawCpProblemSchema>;
export type RawCpProblemInput = z.input<typeof RawCpProblemSchema>;

export const RawCpDatasetSchema = z.object({
  source: z.string(),
  totalProblems: z.number(),
  crawledAt: z.string(),
  problems: z.array(RawCpProblemSchema),
});

export type RawCpDataset = z.infer<typeof RawCpDatasetSchema>;
