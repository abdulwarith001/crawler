import { DocumentFormatter } from './documentFormatter.js';
import { CorpusWriter } from './corpusWriter.js';
import { CorpusStatistics, CorpusStatsReport } from './corpusStatistics.js';
import { JsonReader } from '../storage/jsonReader.js';

export interface CorpusBuilderOptions {
  formatter?: DocumentFormatter;
  statistics?: CorpusStatistics;
}

/**
 * CorpusBuilder responsibility:
 * Orchestrates multi-dataset merging, natural language formatting, text cleaning, stream-writing, and statistics report generation with zero RAM spikes.
 */
export class CorpusBuilder {
  private formatter: DocumentFormatter;
  private statistics: CorpusStatistics;

  constructor(options: CorpusBuilderOptions = {}) {
    this.formatter = options.formatter ?? new DocumentFormatter();
    this.statistics = options.statistics ?? new CorpusStatistics();
  }

  async buildCorpus(inputPaths: string[], outputPath: string): Promise<CorpusStatsReport> {
    console.log('\n==================================================');
    console.log('🚀 STARTING CORPUS BUILDER PIPELINE');
    console.log(`Input Datasets : ${inputPaths.join(', ')}`);
    console.log(`Output Corpus  : ${outputPath}`);
    console.log('==================================================\n');

    const writer = new CorpusWriter(outputPath);
    await writer.init();

    for (const inputPath of inputPaths) {
      console.log(`Processing dataset: ${inputPath}...`);
      let count = 0;

      for await (const record of JsonReader.readLines<Record<string, unknown>>(inputPath)) {
        count++;
        const textBlock = this.formatter.formatDocument(record);
        if (textBlock) {
          writer.writeBlock(textBlock);
          this.statistics.recordDocument(textBlock);
        } else {
          this.statistics.recordSkipped();
        }

        if (count === 1 || count % 500 === 0) {
          process.stdout.write(`\rFormatting corpus: ${count} documents processed...`);
        }
      }

      console.log(`\nProcessed ${count} records from ${inputPath}.\n`);
    }

    await writer.close();

    const report = await this.statistics.generateReport(outputPath);

    console.log('\n==================================================');
    console.log('✅ CORPUS GENERATION COMPLETE');
    console.log(`Documents Processed : ${report.documentsProcessed}`);
    console.log(`Skipped Documents   : ${report.skippedDocuments}`);
    console.log(`Characters Written  : ${report.charactersWritten}`);
    console.log(`Words Written       : ${report.wordsWritten}`);
    console.log(`Estimated Tokens    : ${report.estimatedTokens}`);
    console.log(`Corpus File Size    : ${report.outputSizeFormatted}`);
    console.log(`Generation Time     : ${report.generationTimeMs}ms`);
    console.log('==================================================\n');

    return report;
  }
}
