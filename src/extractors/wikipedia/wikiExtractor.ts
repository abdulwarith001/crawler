import * as cheerio from 'cheerio';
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

    const datasets: ExtractedWikiDataset[] = [];

    for (const filename of rawFiles) {
      log(`Loading Wikipedia dataset: "${filename}"...\n`);

      const rawData = await storage.readRawDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read dataset file "${filename}".`);
        continue;
      }

      // Handle raw array datasets, rawData.articles array, or single raw objects
      const articles = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData.articles)
        ? rawData.articles
        : [rawData];

      for (const item of articles) {
        const title: string = item.title || item.pageTitle || 'Wikipedia Article';
        const url: string = item.url || item.link || `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;
        const html: string = item.html || item.content || item.body || '';
        const pageId: number | undefined = item.pageId || item.pageid || item.id;
        const language: string = item.language || item.lang || 'en';

        if (!html) continue;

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

        const savedPath = await storage.saveExtractedDataset(dataset);
        datasets.push(dataset);

        log(`Detected:`);
        log(`Title: ${title}`);
        log(`Sections: ${dataset.metadata.totalSections}`);
        log(`Tables: ${dataset.metadata.totalTables}`);
        log(`References: ${dataset.metadata.totalReferences}`);
        log(`Categories: ${dataset.metadata.totalCategories}\n`);
        log(`Saved extracted repository.`);
      }
    }

    return datasets;
  }
}
