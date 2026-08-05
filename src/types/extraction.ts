import type { Plugin } from '../plugins/plugin.js';

export interface ExtractionConfig<T = unknown> {
  input: string;
  output: string;
  plugin: Plugin<T>;
}

export interface ExtractionStats {
  totalPages: number;
  extractedCount: number;
  skippedPages: number;
  invalidRecords: number;
  outputPath: string;
}

export interface ExtractedRecord<T = unknown> {
  url: string;
  data: T;
  extractedAt: string;
}
