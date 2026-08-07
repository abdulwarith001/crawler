import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { DocExtractorStorage } from './storage/docExtractorStorage.js';
import { DocExtractorWorkerPool } from './workers/docExtractorWorkerPool.js';
import { ExtractedDocDataset } from './types/index.js';

export type DocExtractorProgressCallback = (message: string) => void;

/**
 * DocExtractor Master Orchestrator:
 * Reads raw documentation HTML/JSON datasets from output/raw/documentation/,
 * dispatches DOM parsing across a 96-thread V8 Worker Pool across all CPU cores,
 * and exports normalized JSON records to output/extracted/documentation/{slug}.json.
 */
export class DocExtractor {
  private readonly configLoader: ExtractorConfigLoader;

  constructor(private readonly customStorage?: DocExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
  }

  public async extract(
    input?: ExtractorConfigInput,
    onProgress?: DocExtractorProgressCallback
  ): Promise<ExtractedDocDataset[]> {
    const config = this.configLoader.load(input);
    const storage = this.customStorage || new DocExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw documentation datasets found in "${config.inputDir}".`);
      return [];
    }

    const cpuCount = os.cpus().length || 4;
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest ? 1 : Math.min(cpuCount, rawFiles.length);

    log(`🔥 UNLEASHING ALL ${cpuCount} V8 WORKER THREADS ACROSS ALL CPU CORES...`);
    const pool = new DocExtractorWorkerPool(cpuCount);

    const datasets: ExtractedDocDataset[] = [];
    let totalExtractedDatasets = 0;
    let totalSections = 0;
    let totalCodeBlocks = 0;
    let errorCount = 0;
    let taskIdCounter = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log(`Processing raw dataset: "${filename}"...`);

        const domainSlug = filename.replace(/\.(json|jsonl)$/i, '');
        const existingExtracted = await storage.loadExtractedUrls(domainSlug);
        if (existingExtracted.size > 0) {
          log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached pages on disk for "${filename}". Resuming...`);
        }

        // Maximum Hardware Saturation: 4,096 parallel page tasks per file
        const pageLimit = pLimit(isSingleFileTest ? 4096 : 1024);
        let fileExtractedCount = 0;
        let skippedCount = 0;
        let totalEvaluatedInFile = 0;
        let lastReportedCount = 0;
        const pageTasks: Promise<void>[] = [];

        for await (const item of storage.streamPages(filename)) {
          totalEvaluatedInFile++;
          if (totalEvaluatedInFile - lastReportedCount >= 5000) {
            lastReportedCount = totalEvaluatedInFile;
            log(`  ⏳ ["${filename}"]: ${totalEvaluatedInFile.toLocaleString()} pages evaluated (${fileExtractedCount.toLocaleString()} new, ${skippedCount.toLocaleString()} cached)...`);
          }

          pageTasks.push(
            pageLimit(async () => {
              try {
                const url: string = item.url || item.link || 'https://example.com/docs';
                if (existingExtracted.has(url.toLowerCase())) {
                  skippedCount++;
                  return;
                }

                const title: string = item.title || item.heading || 'Documentation Page';
                const taskId = ++taskIdCounter;

                const dataset = await pool.extractPage({
                  id: taskId,
                  item,
                  url,
                  title,
                });

                if (!dataset) {
                  return;
                }

                await storage.appendExtractedDataset(dataset, domainSlug);
                await storage.saveExtractedDataset(dataset, domainSlug);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedDatasets++;
                totalSections += dataset.sections.length;
                totalCodeBlocks += dataset.codeBlocks.length;
                fileExtractedCount++;
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [DocExtractor Error] Failed to extract page in "${filename}": ${itemErr.message || String(itemErr)}`);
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

        log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new pages (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
      })
    );

    await Promise.all(fileTasks);
    await pool.terminate();

    log(`\n========================================`);
    log(`  Documentation Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Datasets  : ${totalExtractedDatasets.toLocaleString()}`);
    log(`  Total Sections      : ${totalSections.toLocaleString()}`);
    log(`  Total Code Blocks   : ${totalCodeBlocks.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
