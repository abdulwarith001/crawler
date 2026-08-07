import * as cheerio from 'cheerio';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { CodeBlockExtractor } from './html/codeBlockExtractor.js';
import { TableExtractor } from './html/tableExtractor.js';
import { LinkExtractor } from './html/linkExtractor.js';
import { SectionClassifier } from './classification/sectionClassifier.js';
import { DocExtractorStorage } from './storage/docExtractorStorage.js';
import { ExtractedDocDataset, DocPage } from './types/index.js';
import { DEFAULT_DOC_IGNORED_PATHS } from '../../plugins/documentation/config/docConfig.js';
import { LanguageFilter } from '../../plugins/documentation/filters/languageFilter.js';

export type DocExtractorProgressCallback = (message: string) => void;

/**
 * DocExtractor Master Orchestrator:
 * Reads raw documentation HTML/JSON files, executes HTML parsers & section classifiers,
 * and exports normalized JSON records to output/extracted/documentation/{slug}.json.
 */
export class DocExtractor {
  private readonly configLoader: ExtractorConfigLoader;
  private readonly codeExtractor: CodeBlockExtractor;
  private readonly tableExtractor: TableExtractor;
  private readonly linkExtractor: LinkExtractor;
  private readonly sectionClassifier: SectionClassifier;
  private readonly languageFilter: LanguageFilter;
  private readonly ignoredPaths: string[];

  constructor(private readonly customStorage?: DocExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
    this.codeExtractor = new CodeBlockExtractor();
    this.tableExtractor = new TableExtractor();
    this.linkExtractor = new LinkExtractor();
    this.sectionClassifier = new SectionClassifier();
    this.languageFilter = new LanguageFilter();
    this.ignoredPaths = DEFAULT_DOC_IGNORED_PATHS;
  }

  /**
   * Extracts raw documentation pages into structured ExtractedDocDataset JSON records.
   *
   * @param input ExtractorConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of ExtractedDocDataset objects
   */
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

    const datasets: ExtractedDocDataset[] = [];
    let errorCount = 0;

    for (const filename of rawFiles) {
      log(`Loading documentation page: "${filename}"...\n`);

      const rawData = await storage.readRawDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read dataset file "${filename}".`);
        continue;
      }

      // Handle raw array datasets, rawData.pages array, or single raw objects
      const pages = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData.pages)
        ? rawData.pages
        : [rawData];

      for (const item of pages) {
        try {
          const url: string = item.url || item.link || 'https://example.com/docs';
          const rawHtml: string = item.html || item.content || item.body || '';
          const title: string = item.title || item.heading || 'Documentation Page';

          if (!rawHtml) continue;

          // Skip non-English locales
          const langResult = this.languageFilter.shouldKeep(url);
          if (!langResult.allowed) {
            log(`[Extractor Skip] ${langResult.reason}: ${url}`);
            continue;
          }

          // Skip ignored utility/archive/assembly/marketing paths
          const shouldIgnorePath = this.ignoredPaths.some((ignored) =>
            url.toLowerCase().includes(ignored.toLowerCase())
          );
          if (shouldIgnorePath) {
            log(`[Extractor Skip] Skipping ignored route: ${url}`);
            continue;
          }

          // Skip historical software release version routes (e.g., /1.51.0/ or /1.51/ in Rust docs)
          if (/\/\d+\.\d+(\.\d+)?\//.test(url)) {
            log(`[Extractor Skip] Skipping historical version route: ${url}`);
            continue;
          }

          const $ = cheerio.load(rawHtml);

          const page: DocPage = {
            url,
            title: $('title').text().trim() || title,
            language: $('html').attr('lang') || 'en',
            siteName: $('meta[property="og:site_name"]').attr('content') || undefined,
          };

          const sections = this.sectionClassifier.extractSections($);
          const codeBlocks = this.codeExtractor.extractCodeBlocks($);
          const tables = this.tableExtractor.extractTables($);
          const links = this.linkExtractor.extractLinks($, url);

          const dataset: ExtractedDocDataset = {
            page,
            sections,
            codeBlocks,
            tables,
            links,
            metadata: {
              extractedAt: new Date().toISOString(),
              totalSections: sections.length,
              totalCodeBlocks: codeBlocks.length,
              totalTables: tables.length,
              totalLinks: links.length,
            },
          };

          let slug = filename.replace(/\.json$/i, '');
          if (pages.length > 1) {
            const pathSlug = url.split('/').pop() || 'page';
            slug = `${slug}_${pathSlug}`;
          }

          const savedPath = await storage.saveExtractedDataset(dataset, slug);
          datasets.push(dataset);

          log(`Detected:`);
          log(`Title: ${page.title}`);
          log(`Sections: ${sections.length}`);
          log(`Code Blocks: ${codeBlocks.length}`);
          log(`Tables: ${tables.length}`);
          log(`Links: ${links.length}\n`);
          log(`Saved extracted repository.`);
        } catch (itemErr: any) {
          errorCount++;
          log(`❌ [Extractor Error] Failed to extract page in "${filename}": ${itemErr.message || String(itemErr)}`);
        }
      }
    }

    const totalCodeBlocks = datasets.reduce((acc, d) => acc + (d.codeBlocks ? d.codeBlocks.length : 0), 0);
    const totalSections = datasets.reduce((acc, d) => acc + (d.sections ? d.sections.length : 0), 0);

    log(`\n========================================`);
    log(`  Documentation Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Datasets  : ${datasets.length}`);
    log(`  Total Sections      : ${totalSections.toLocaleString()}`);
    log(`  Total Code Blocks   : ${totalCodeBlocks.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
