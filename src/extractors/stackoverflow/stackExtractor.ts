import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { StackExtractorStorage } from './storage/stackExtractorStorage.js';
import { StackExtractorWorkerPool } from './workers/stackExtractorWorkerPool.js';
import { ExtractedStackDataset } from './types/index.js';

export type StackExtractorProgressCallback = (message: string) => void;

/**
 * StackExtractor Master Orchestrator:
 * Reads raw Stack Overflow Q&A JSON files, executes code extractors & topic detectors
 * across a multi-threaded V8 worker pool, and exports normalized JSON records to output/extracted/stackoverflow/{question_id}.json.
 */
export class StackExtractor {
  private readonly configLoader: ExtractorConfigLoader;

  constructor(private readonly customStorage?: StackExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
  }

  /**
   * Extracts raw Stack Overflow datasets into structured ExtractedStackDataset JSON records.
   *
   * @param input ExtractorConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of ExtractedStackDataset objects
   */
  public async extract(
    input?: ExtractorConfigInput,
    onProgress?: StackExtractorProgressCallback
  ): Promise<ExtractedStackDataset[]> {
    const config = this.configLoader.load(input);
    const storage = this.customStorage || new StackExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw Stack Overflow datasets found in "${config.inputDir}".`);
      return [];
    }

    const cpuCount = os.cpus().length || 4;
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest ? 1 : Math.min(cpuCount, rawFiles.length);

    log(`🔥 UNLEASHING STACKOVERFLOW MULTI-THREADED V8 WORKER ENGINE ACROSS ${cpuCount} CPU CORES...`);
    const pool = new StackExtractorWorkerPool(cpuCount);

    const datasets: ExtractedStackDataset[] = [];
    let totalExtractedQuestions = 0;
    let totalCodeBlocks = 0;
    let errorCount = 0;
    let taskIdCounter = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log(`Loading Stack Overflow dataset: "${filename}"...\n`);

        const tagSlug = filename.replace(/\.(json|jsonl)$/i, '');
        const existingExtracted = await storage.loadExtractedQuestionIds(tagSlug);
        if (existingExtracted.size > 0) {
          log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached questions on disk for "${filename}". Resuming...`);
        }

        // Maximum Hardware Saturation: 4,096 parallel question tasks per file
        const pageLimit = pLimit(isSingleFileTest ? 4096 : 1024);
        let fileExtractedCount = 0;
        let skippedCount = 0;
        let totalEvaluatedInFile = 0;
        let lastReportedCount = 0;
        const pageTasks: Promise<void>[] = [];

        for await (const rawItem of storage.streamPages(filename)) {
          totalEvaluatedInFile++;
          if (totalEvaluatedInFile - lastReportedCount >= 5000) {
            lastReportedCount = totalEvaluatedInFile;
            log(`  ⏳ ["${filename}"]: ${totalEvaluatedInFile.toLocaleString()} questions evaluated (${fileExtractedCount.toLocaleString()} new, ${skippedCount.toLocaleString()} cached)...`);
          }

          pageTasks.push(
            pageLimit(async () => {
              try {
                const questionId: number = rawItem.question_id || rawItem.id || 0;
                if (!questionId) return;

                if (existingExtracted.has(questionId)) {
                  skippedCount++;
                  return;
                }

                const taskId = ++taskIdCounter;
                const dataset = await pool.extractQuestion({ id: taskId, rawItem });

                if (!dataset) {
                  return;
                }

                await storage.appendExtractedDataset(dataset, tagSlug);
                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedQuestions++;
                totalCodeBlocks += dataset.codeBlocks.length;
                fileExtractedCount++;
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [StackExtractor Error] Failed to extract question in "${filename}": ${itemErr.message || String(itemErr)}`);
              }
            })
          );

          if (pageTasks.length >= 10000) {
            await Promise.all(pageTasks.splice(0, pageTasks.length));
          }
        }

        if (pageTasks.length > 0) {
          await Promise.all(pageTasks);
        }

        log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new questions (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
      })
    );

    await Promise.all(fileTasks);
    await pool.terminate();

    log(`\n========================================`);
    log(`  Stack Overflow Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Questions : ${totalExtractedQuestions.toLocaleString()}`);
    log(`  Total Code Blocks   : ${totalCodeBlocks.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
