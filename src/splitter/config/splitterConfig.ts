import { z } from 'zod';

/**
 * Allocation Objective Schema for Global Weighted Allocator
 */
export const AllocationObjectiveSchema = z.enum([
  'normalized_squared_error',
  'absolute_percentage_error',
]);
export type AllocationObjective = z.infer<typeof AllocationObjectiveSchema>;

/**
 * Zod Schema for Splitter Configuration
 */
export const SplitterConfigSchema = z.object({
  inputDir: z.string().optional(),
  inputPath: z.string().default('output/corpus/corpus.jsonl'),
  outputDir: z.string().default('output/datasets'),
  trainRatio: z.number().min(0).max(1).default(0.90),
  validationRatio: z.number().min(0).max(1).default(0.05),
  testRatio: z.number().min(0).max(1).default(0.05),
  seed: z.number().int().default(42),
  shuffle: z.boolean().default(true),
  groupingEnabled: z.boolean().default(true),
  allocationObjective: AllocationObjectiveSchema.default('normalized_squared_error'),
  maxSwapCandidates: z.number().int().positive().default(100),
  maxRefinementIterations: z.number().int().nonnegative().default(10),
  manifestOutputPath: z.string().optional(),
});

export type SplitterConfigInput = Partial<z.input<typeof SplitterConfigSchema>>;
export type SplitterConfig = z.infer<typeof SplitterConfigSchema>;
