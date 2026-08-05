import type { Transformer } from '../transformers/transformer.js';

export interface TransformationConfig<TRecord = Record<string, unknown>> {
  input: string;
  output: string;
  transformers: Transformer<TRecord>[];
}

export interface TransformationStats {
  totalRecordsRead: number;
  transformedCount: number;
  skippedCount: number;
  outputPath: string;
}
