import { z } from 'zod';
import { Transformer } from '../transformers/transformer.js';
import { TransformationConfig, TransformationStats } from '../types/transformation.js';
import { JsonReader } from '../storage/jsonReader.js';
import { JsonWriter } from '../storage/jsonWriter.js';
import { JsonlStreamWriter } from '../storage/jsonlStream.js';
import { TransformationPipeline } from './transformationPipeline.js';

export interface TransformationEngineOptions<TRecord = Record<string, unknown>>
  extends TransformationConfig<TRecord> {
  schema?: z.ZodType<TRecord>;
}

/**
 * TransformationEngine Coordinator
 *
 * Responsibilities:
 * - Read structured JSON/JSONL dataset files via JsonReader / JsonlStreamReader.
 * - Pass every record object through the TransformationPipeline.
 * - Execute ordered transformers polymorphically (Brand, Power, Price, Date, etc.).
 * - Validate transformed records against Zod schemas.
 * - Collect cleaned records and produce structured logs.
 * - Write the finalized dataset to disk via JsonWriter or JsonlStreamWriter.
 */
export class TransformationEngine<TRecord = Record<string, unknown>> {
  private pipeline: TransformationPipeline<TRecord>;

  constructor() {
    this.pipeline = new TransformationPipeline<TRecord>();
  }

  /**
   * Executes the full data transformation pipeline on an input JSON dataset file.
   *
   * @param options Options containing input file, output file, transformer pipeline, and optional Zod schema
   */
  async run(options: TransformationEngineOptions<TRecord>): Promise<TransformationStats> {
    console.log('\n==================================================');
    console.log(`🚀 STARTING TRANSFORMATION ENGINE`);
    console.log(`Reading ${options.input}\n`);

    // Log transformer pipeline order
    for (const transformer of options.transformers) {
      console.log(`Running ${transformer.name}`);
    }
    console.log('');

    const isJsonlInput = options.input.endsWith('.jsonl') || options.input.endsWith('.tmp.jsonl');
    const isJsonlOutput = options.output.endsWith('.jsonl') || options.output.endsWith('.tmp.jsonl');

    let totalRecordsRead = 0;
    let transformedCount = 0;
    let skippedCount = 0;

    if (isJsonlInput || isJsonlOutput) {
      const streamWriter = isJsonlOutput ? new JsonlStreamWriter(options.output) : null;
      if (streamWriter) {
        await streamWriter.init();
      }

      const inMemoryRecords: TRecord[] = [];

      for await (const record of JsonReader.readLines<TRecord>(options.input)) {
        totalRecordsRead++;
        const result = await this.pipeline.processRecord(
          record,
          options.transformers,
          options.schema
        );

        if (result.success && result.record) {
          if (streamWriter) {
            streamWriter.writeRecord(result.record);
          } else {
            inMemoryRecords.push(result.record);
          }
          transformedCount++;
        } else {
          skippedCount++;
          if (result.error) {
            console.warn(`⚠️ Transformation skipped: ${result.error}`);
          }
        }

        if (totalRecordsRead % 5000 === 0) {
          process.stdout.write(`\rTransformed ${totalRecordsRead} records...`);
        }
      }

      if (streamWriter) {
        await streamWriter.close();
      } else {
        await JsonWriter.write(options.output, inMemoryRecords);
      }
    } else {
      const records = (await JsonReader.read(options.input)) as unknown as TRecord[];
      totalRecordsRead = records.length;
      console.log(`Loaded ${records.length} records\n`);

      const cleanedRecords: TRecord[] = [];

      for (const record of records) {
        const result = await this.pipeline.processRecord(
          record,
          options.transformers,
          options.schema
        );

        if (result.success && result.record) {
          cleanedRecords.push(result.record);
          transformedCount++;
        } else {
          skippedCount++;
          if (result.error) {
            console.warn(`⚠️ Transformation skipped: ${result.error}`);
          }
        }
      }

      await JsonWriter.write(options.output, cleanedRecords);
    }

    console.log(`Validated ${transformedCount} records\n`);
    if (skippedCount > 0) {
      console.log(`Skipped ${skippedCount} invalid records\n`);
    }

    console.log(`Saved ${options.output}`);
    console.log('==================================================\n');

    return {
      totalRecordsRead,
      transformedCount,
      skippedCount,
      outputPath: options.output,
    };
  }
}

