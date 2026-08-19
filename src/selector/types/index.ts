import { z } from 'zod';

export const SelectionConfigSchema = z.object({
  sourceBudgets: z.record(z.string(), z.number().int().positive()).default({}),
  githubLanguageBudgets: z.record(z.string(), z.number().int().positive()).default({}),
  inputDir: z.string().default('output/deduplicated'),
  outputDir: z.string().default('output/selected'),
  reportOutputPath: z.string().default('output/selected/selection_report.json'),
});

export type SelectionConfig = z.infer<typeof SelectionConfigSchema>;
export type SelectionConfigInput = Partial<SelectionConfig>;

export interface SelectionLanguageStats {
  configuredBudget: number | null;
  candidateTokens: number;
  candidateDocuments: number;
  selectedTokens: number;
  selectedDocuments: number;
  overshootTokens: number;
  deficitTokens?: number;
  absorbedSurplusTokens?: number;
  absorbedSurplusDocuments?: number;
}

export interface SelectionSourceReport {
  source: string;
  configuredBudget: number | null;
  candidateTokens: number;
  candidateDocuments: number;
  selectedTokens: number;
  selectedDocuments: number;
  overshootTokens: number;
  totalDeficitTokens?: number;
  totalSurplusRefilledTokens?: number;
  languages?: Record<string, SelectionLanguageStats>;
}

export interface SelectionReport {
  totalCandidateTokens: number;
  totalCandidateDocuments: number;
  totalSelectedTokens: number;
  totalSelectedDocuments: number;
  sources: Record<string, SelectionSourceReport>;
  generatedAt: string;
}
