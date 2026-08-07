import pLimit from 'p-limit';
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
    let totalExtractedDatasets = 0;
    let totalSections = 0;
    let totalCodeBlocks = 0;
    let errorCount = 0;

    for (const filename of rawFiles) {
      log(`Processing raw dataset: "${filename}"...`);

      const domainSlug = filename.replace(/\.(json|jsonl)$/i, '');
      const existingExtracted = await storage.loadExtractedUrls(domainSlug);
      if (existingExtracted.size > 0) {
        log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached pages on disk. Resuming extraction...`);
      }

      const pageLimit = pLimit(64);
      let fileExtractedCount = 0;
      let skippedCount = 0;
      const pageTasks: Promise<void>[] = [];

      for await (const item of storage.streamPages(filename)) {
        pageTasks.push(
          pageLimit(async () => {
            try {
              const url: string = item.url || item.link || 'https://example.com/docs';
              if (existingExtracted.has(url.toLowerCase())) {
                skippedCount++;
                return;
              }

              const rawHtml: string = item.html || item.content || item.body || '';
              const title: string = item.title || item.heading || 'Documentation Page';

              if (!rawHtml) return;

              // Skip non-English locales
              const langResult = this.languageFilter.shouldKeep(url);
              if (!langResult.allowed) return;

              // Skip ignored utility/archive/assembly/marketing paths
              const shouldIgnorePath = this.ignoredPaths.some((ignored) =>
                url.toLowerCase().includes(ignored.toLowerCase())
              );
              if (shouldIgnorePath) return;

              // Skip historical software release version routes
              if (/\/\d+\.\d+(\.\d+)?\//.test(url)) return;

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

              await storage.saveExtractedDataset(dataset, domainSlug);
              datasets.push(dataset);
              totalExtractedDatasets++;
              totalSections += sections.length;
              totalCodeBlocks += codeBlocks.length;
              fileExtractedCount++;
            } catch (itemErr: any) {
              errorCount++;
              log(`❌ [Extractor Error] Failed to extract page in "${filename}": ${itemErr.message || String(itemErr)}`);
            }
          })
        );

        if (pageTasks.length >= 500) {
          await Promise.all(pageTasks.splice(0, pageTasks.length));
        }
      }

      if (pageTasks.length > 0) {
        await Promise.all(pageTasks);
      }

      log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new pages (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
    }

    log(`\n========================================`);
    log(`  Documentation Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Pages     : ${totalExtractedDatasets.toLocaleString()}`);
    log(`  Total Sections      : ${totalSections.toLocaleString()}`);
    log(`  Total Code Blocks   : ${totalCodeBlocks.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
