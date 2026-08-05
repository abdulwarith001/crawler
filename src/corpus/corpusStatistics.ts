import * as fs from 'node:fs/promises';
import * as path from 'node:path';

export interface CorpusStatsReport {
  documentsProcessed: number;
  skippedDocuments: number;
  charactersWritten: number;
  wordsWritten: number;
  estimatedTokens: number;
  outputSizeBytes: number;
  outputSizeFormatted: string;
  generationTimeMs: number;
}

/**
 * CorpusStatistics responsibility:
 * Accumulates dataset metrics (doc count, words, estimated GPT tokens, file size) and persists stats JSON.
 */
export class CorpusStatistics {
  private documentsProcessed = 0;
  private skippedDocuments = 0;
  private charactersWritten = 0;
  private wordsWritten = 0;
  private startTime = Date.now();

  recordDocument(textBlock: string): void {
    this.documentsProcessed++;
    this.charactersWritten += textBlock.length;

    const words = textBlock.trim().split(/\s+/).filter((w) => w.length > 0).length;
    this.wordsWritten += words;
  }

  recordSkipped(): void {
    this.skippedDocuments++;
  }

  async generateReport(outputPath: string): Promise<CorpusStatsReport> {
    const generationTimeMs = Date.now() - this.startTime;
    let outputSizeBytes = 0;

    try {
      const fileStat = await fs.stat(outputPath);
      outputSizeBytes = fileStat.size;
    } catch {
      // File might not exist
    }

    const estimatedTokens = Math.round(this.wordsWritten * 1.3);

    const report: CorpusStatsReport = {
      documentsProcessed: this.documentsProcessed,
      skippedDocuments: this.skippedDocuments,
      charactersWritten: this.charactersWritten,
      wordsWritten: this.wordsWritten,
      estimatedTokens,
      outputSizeBytes,
      outputSizeFormatted: this.formatBytes(outputSizeBytes),
      generationTimeMs,
    };

    const statsPath = outputPath.endsWith('.txt')
      ? outputPath.replace(/\.txt$/, '.stats.json')
      : `${outputPath}.stats.json`;

    await fs.mkdir(path.dirname(statsPath), { recursive: true });
    await fs.writeFile(statsPath, JSON.stringify(report, null, 2), 'utf-8');

    return report;
  }

  private formatBytes(bytes: number): string {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }
}
