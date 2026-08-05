import { z } from 'zod';
import { Plugin } from '../plugins/plugin.js';
import { ExtractionConfig, ExtractionStats } from '../types/extraction.js';
import { JsonReader } from '../storage/jsonReader.js';
import { JsonWriter } from '../storage/jsonWriter.js';
import { JsonlStreamWriter } from '../storage/jsonlStream.js';
import { ExtractionPipeline } from './pipeline.js';
import { CrawledPage } from '../types/index.js';

export interface ExtractionEngineOptions<T> extends ExtractionConfig<T> {
  schema?: z.ZodType<T>;
}

/**
 * ExtractionEngine Coordinator
 *
 * Responsibilities:
 * - Read crawler dataset files via JsonReader / JsonlStreamReader.
 * - Iterate over pages and process them through the ExtractionPipeline.
 * - Execute the configured Plugin polymorphically.
 * - Collect valid records, track skip/invalid stats, and produce logs.
 * - Persist the final extracted dataset via JsonWriter or JsonlStreamWriter.
 */
export class ExtractionEngine<T = unknown> {
  private pipeline: ExtractionPipeline<T>;

  constructor() {
    this.pipeline = new ExtractionPipeline<T>();
  }

  /**
   * Executes the extraction workflow for a given dataset and plugin.
   *
   * @param options Configuration options specifying input file, output path, plugin, and optional Zod schema.
   */
  async run(options: ExtractionEngineOptions<T>): Promise<ExtractionStats> {
    console.log('\n==================================================');
    console.log(`🚀 STARTING EXTRACTION ENGINE`);
    console.log(`Reading ${options.input}\n`);
    console.log(`Running ${options.plugin.name}\n`);

    const isJsonlInput = options.input.endsWith('.jsonl') || options.input.endsWith('.tmp.jsonl');
    const isJsonlOutput = options.output.endsWith('.jsonl') || options.output.endsWith('.tmp.jsonl');

    let totalPages = 0;
    let extractedCount = 0;
    let skippedPages = 0;
    let invalidRecords = 0;

    if (isJsonlInput || isJsonlOutput) {
      const streamWriter = isJsonlOutput ? new JsonlStreamWriter(options.output) : null;
      if (streamWriter) {
        await streamWriter.init();
      }

      const inMemoryRecords: T[] = [];

      for await (const page of JsonReader.readLines<CrawledPage>(options.input)) {
        totalPages++;
        const result = await this.pipeline.processPage(page, options.plugin, options.schema);

        if (result.status === 'extracted' && result.record) {
          if (streamWriter) {
            streamWriter.writeRecord(result.record);
          } else {
            inMemoryRecords.push(result.record);
          }
          extractedCount++;
        } else if (result.status === 'invalid') {
          invalidRecords++;
          skippedPages++;
          if (result.error) {
            console.warn(`⚠️ [${options.plugin.name}] Invalid record on ${page.url}: ${result.error}`);
          }
        } else {
          skippedPages++;
        }

        if (totalPages % 5000 === 0) {
          process.stdout.write(`\rProcessed ${totalPages} pages...`);
        }
      }

      if (streamWriter) {
        await streamWriter.close();
      } else {
        await JsonWriter.write(options.output, inMemoryRecords);
      }
    } else {
      const pages = await JsonReader.read(options.input);
      totalPages = pages.length;
      console.log(`Loaded ${pages.length} pages\n`);

      const records: T[] = [];

      for (const page of pages) {
        const result = await this.pipeline.processPage(page, options.plugin, options.schema);

        if (result.status === 'extracted' && result.record) {
          records.push(result.record);
          extractedCount++;
        } else if (result.status === 'invalid') {
          invalidRecords++;
          skippedPages++;
          if (result.error) {
            console.warn(`⚠️ [${options.plugin.name}] Invalid record on ${page.url}: ${result.error}`);
          }
        } else {
          skippedPages++;
        }
      }

      await JsonWriter.write(options.output, records);
    }

    console.log(`Processed ${totalPages} pages\n`);
    console.log(`Extracted ${extractedCount} records\n`);
    console.log(`Skipped ${skippedPages} pages\n`);
    console.log(`Saved ${options.output}`);
    console.log('==================================================\n');

    return {
      totalPages,
      extractedCount,
      skippedPages,
      invalidRecords,
      outputPath: options.output,
    };
  }
}

