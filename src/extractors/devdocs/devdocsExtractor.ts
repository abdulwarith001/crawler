import pLimit from 'p-limit';
import os from 'node:os';
import { DevDocsExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { DevDocsExtractorConfig, DevDocsExtractorConfigInput } from './config/extractorConfig.js';
import { DevDocsExtractorStorage } from './storage/devdocsExtractorStorage.js';
import { HtmlArticleParser } from './parsers/htmlArticleParser.js';
import { ExtractedDevDocsDataset, ExtractedDevDocsArticle } from './types/index.js';

export type DevDocsExtractorProgressCallback = (message: string) => void;

export class DevDocsExtractor {
  private readonly configLoader: DevDocsExtractorConfigLoader;
  private readonly parser: HtmlArticleParser;

  constructor(private readonly customStorage?: DevDocsExtractorStorage) {
    this.configLoader = new DevDocsExtractorConfigLoader();
    this.parser = new HtmlArticleParser();
  }

  public async extract(
    input?: DevDocsExtractorConfigInput,
    onProgress?: DevDocsExtractorProgressCallback
  ): Promise<ExtractedDevDocsDataset[]> {
    const config: DevDocsExtractorConfig = this.configLoader.load(input);
    const storage = this.customStorage || new DevDocsExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw DevDocs datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 Starting Stage 2 DevDocs Extractor...`);
    log(`Found ${rawFiles.length} raw datasets in "${config.inputDir}".\n`);

    const cpuCount = Math.min(os.cpus().length || 4, 8);
    const limit = pLimit(cpuCount);

    const results: ExtractedDevDocsDataset[] = [];
    let totalExtractedDatasets = 0;
    let totalArticlesParsed = 0;
    let totalCodeBlocks = 0;

    const tasks = rawFiles.map((filePath) =>
      limit(async () => {
        try {
          const rawData = await storage.readRawDataset(filePath);

          if (!config.overwrite && (await storage.isExtracted(rawData.slug))) {
            log(`  ℹ️ [${rawData.slug}] Already extracted. Skipping...`);
            const cached = await storage.loadExtractedDataset(rawData.slug);
            if (cached) {
              results.push(cached);
              totalArticlesParsed += cached.totalArticles;
            }
            return;
          }

          log(`  ⚙️ [${rawData.slug}] Extracting ${rawData.entries.length.toLocaleString()} articles...`);

          const extractedArticles: ExtractedDevDocsArticle[] = [];
          for (const entry of rawData.entries) {
            const article = this.parser.parse(
              rawData.slug,
              entry.path,
              entry.html,
              entry.title ?? undefined,
              entry.type ?? undefined
            );
            extractedArticles.push(article);
            totalCodeBlocks += article.codeBlocks.length;
          }

          const extractedDataset: ExtractedDevDocsDataset = {
            slug: rawData.slug,
            name: rawData.name,
            type: rawData.type,
            version: rawData.version,
            release: rawData.release,
            mtime: rawData.mtime,
            attribution: rawData.attribution,
            homeUrl: rawData.homeUrl,
            sourceCodeUrl: rawData.sourceCodeUrl,
            totalArticles: extractedArticles.length,
            articles: extractedArticles,
          };

          await storage.saveExtractedDataset(extractedDataset);
          results.push(extractedDataset);
          totalExtractedDatasets++;
          totalArticlesParsed += extractedArticles.length;

          log(`  ✅ [${rawData.slug}] Extracted ${extractedArticles.length.toLocaleString()} articles.`);
        } catch (err: any) {
          log(`  ❌ Failed to extract "${filePath}": ${err?.message || String(err)}`);
        }
      })
    );

    await Promise.all(tasks);

    log(`\n========================================`);
    log(`  DevDocs Extraction Summary`);
    log(`========================================`);
    log(`  Datasets Processed : ${totalExtractedDatasets}`);
    log(`  Articles Extracted : ${totalArticlesParsed.toLocaleString()}`);
    log(`  Code Blocks Parsed : ${totalCodeBlocks.toLocaleString()}`);
    log(`========================================\n`);

    return results;
  }
}
