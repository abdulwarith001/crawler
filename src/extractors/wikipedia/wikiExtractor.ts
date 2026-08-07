import * as cheerio from 'cheerio';
import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { InfoboxExtractor } from './html/infoboxExtractor.js';
import { ReferenceExtractor } from './html/referenceExtractor.js';
import { CategoryExtractor } from './html/categoryExtractor.js';
import { TableExtractor } from './html/tableExtractor.js';
import { BlockClassifier } from './classification/blockClassifier.js';
import { WikiExtractorStorage } from './storage/wikiExtractorStorage.js';
import { ExtractedWikiDataset } from './types/index.js';

export type WikiExtractorProgressCallback = (message: string) => void;

/**
 * WikiExtractor Master Orchestrator:
 * Reads raw Wikipedia article HTML/JSON files, executes parsers & classifiers,
 * and exports normalized JSON records to output/extracted/wikipedia/{slug}.json.
 */
export class WikiExtractor {
  private readonly configLoader: ExtractorConfigLoader;
  private readonly infoboxExtractor: InfoboxExtractor;
  private readonly referenceExtractor: ReferenceExtractor;
  private readonly categoryExtractor: CategoryExtractor;
  private readonly tableExtractor: TableExtractor;
  private readonly blockClassifier: BlockClassifier;

  constructor(private readonly customStorage?: WikiExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
    this.infoboxExtractor = new InfoboxExtractor();
    this.referenceExtractor = new ReferenceExtractor();
    this.categoryExtractor = new CategoryExtractor();
    this.tableExtractor = new TableExtractor();
    this.blockClassifier = new BlockClassifier();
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

    log(`🚀 Launching Wikipedia High-Throughput Extractor across ${fileConcurrency} CPU threads...`);

    const datasets: ExtractedWikiDataset[] = [];
    let totalExtractedArticles = 0;
    let totalSections = 0;
    let errorCount = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log(`Processing raw Wikipedia dataset: "${filename}"...`);

        const domainSlug = filename.replace(/\.(json|jsonl)$/i, '');
        const existingExtracted = await storage.loadExtractedUrls(domainSlug);
        if (existingExtracted.size > 0) {
          log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached articles on disk for "${filename}". Resuming...`);
        }

        // Maximum hardware saturation: 512 concurrent article extractions per file
        const pageLimit = pLimit(isSingleFileTest ? 512 : 128);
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

                const html: string = rawItem.html || rawItem.content || rawItem.body || '';
                const pageId: number | undefined = rawItem.pageId || rawItem.pageid || rawItem.id;
                const language: string = rawItem.language || rawItem.lang || 'en';

                if (!html) return;

                const $ = cheerio.load(html);

                const infobox = this.infoboxExtractor.extractInfobox($);
                const references = this.referenceExtractor.extractReferences($);
                const categories = this.categoryExtractor.extractCategories($);
                const tables = this.tableExtractor.extractTables($);

                const { summary, sections } = this.blockClassifier.extractSectionsAndSummary(html);

                const dataset: ExtractedWikiDataset = {
                  article: {
                    pageId,
                    title,
                    url,
                    language,
                  },
                  summary,
                  sections,
                  infobox,
                  tables,
                  references,
                  categories,
                  metadata: {
                    extractedAt: new Date().toISOString(),
                    totalSections: sections.length,
                    totalTables: tables.length,
                    totalReferences: references.length,
                    totalCategories: categories.length,
                  },
                };

                await storage.appendExtractedDataset(dataset, domainSlug);
                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedArticles++;
                totalSections += sections.length;
                fileExtractedCount++;
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [WikiExtractor Error] Failed to extract article in "${filename}": ${itemErr.message || String(itemErr)}`);
              }
            })
          );

          if (pageTasks.length >= 5000) {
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
