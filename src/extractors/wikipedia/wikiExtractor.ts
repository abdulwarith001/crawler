import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { WikiExtractorStorage } from './storage/wikiExtractorStorage.js';
import { WikiExtractorWorkerPool } from './workers/wikiExtractorWorkerPool.js';
import { ExtractedWikiDataset } from './types/index.js';

export type WikiExtractorProgressCallback = (message: string) => void;

/**
 * WikiExtractor Master Orchestrator:
 * Reads raw Wikipedia article HTML/JSON files, executes parsers & classifiers
 * across a multi-threaded V8 worker pool, and exports normalized JSON records to output/extracted/wikipedia/{slug}.json.
 */
export class WikiExtractor {
  private readonly configLoader: ExtractorConfigLoader;

  constructor(private readonly customStorage?: WikiExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
  }

  /**
   * Extracts raw Wikipedia datasets into structured ExtractedWikiDataset JSON records.
   *
   * @param input ExtractorConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of ExtractedWikiDataset objects
   */
  public async extract(
    input?: ExtractorConfigInput,
    onProgress?: WikiExtractorProgressCallback
  ): Promise<ExtractedWikiDataset[]> {
    const config = this.configLoader.load(input);
    const storage = this.customStorage || new WikiExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw Wikipedia datasets found in "${config.inputDir}".`);
      return [];
    }

    const cpuCount = os.cpus().length || 4;
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest ? 1 : Math.min(cpuCount, rawFiles.length);

    log(`🔥 UNLEASHING WIKIPEDIA MULTI-THREADED V8 WORKER ENGINE ACROSS ${cpuCount} CPU CORES...`);
    const pool = new WikiExtractorWorkerPool(cpuCount);

    const datasets: ExtractedWikiDataset[] = [];
    let totalExtractedArticles = 0;
    let totalSections = 0;
    let errorCount = 0;
    let taskIdCounter = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log(`Processing raw Wikipedia dataset: "${filename}"...`);

        const domainSlug = filename.replace(/\.(json|jsonl)$/i, '');
        const existingExtracted = await storage.loadExtractedUrls(domainSlug);
        if (existingExtracted.size > 0) {
          log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached articles on disk for "${filename}". Resuming...`);
        }

        // Maximum Hardware Saturation: 4,096 parallel article tasks per file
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
            log(`  ⏳ ["${filename}"]: ${totalEvaluatedInFile.toLocaleString()} articles evaluated (${fileExtractedCount.toLocaleString()} new, ${skippedCount.toLocaleString()} cached)...`);
          }

          pageTasks.push(
            pageLimit(async () => {
              try {
                const title: string = rawItem.title || rawItem.pageTitle || 'Wikipedia Article';
                const url: string = rawItem.url || rawItem.link || `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;

                if (existingExtracted.has(url.toLowerCase())) {
                  skippedCount++;
                  return;
                }

                const taskId = ++taskIdCounter;
                const dataset = await pool.extractArticle({ id: taskId, rawItem });

                if (!dataset) {
                  return;
                }

                await storage.appendExtractedDataset(dataset, domainSlug);
                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedArticles++;
                totalSections += dataset.sections.length;
                fileExtractedCount++;
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [WikiExtractor Error] Failed to extract article in "${filename}": ${itemErr.message || String(itemErr)}`);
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

        log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new articles (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
      })
    );

    await Promise.all(fileTasks);
    await pool.terminate();

    log(`\n========================================`);
    log(`  Wikipedia Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Articles  : ${totalExtractedArticles.toLocaleString()}`);
    log(`  Total Sections      : ${totalSections.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
