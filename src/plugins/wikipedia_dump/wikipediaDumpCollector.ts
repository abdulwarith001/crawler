import fs from 'node:fs';
import { Readable } from 'node:stream';
import axios from 'axios';
import { WikiDumpConfigLoader } from './config/wikiDumpConfigLoader.js';
import { WikiDumpConfig, WikiDumpConfigInput } from './config/wikiDumpConfig.js';
import { WikiXmlStreamParser } from './stream/wikiXmlStreamParser.js';
import { ShardedWikiWriter } from './stream/shardedWikiWriter.js';
import { WikitextCleaner } from './cleaner/wikitextCleaner.js';
import { StemCategoryFilter } from './cleaner/stemCategoryFilter.js';
import { WikiDumpArticle } from './types/index.js';

export type WikiDumpProgressCallback = (message: string) => void;

export class WikipediaDumpCollector {
  private readonly configLoader: WikiDumpConfigLoader;
  private readonly streamParser: WikiXmlStreamParser;
  private readonly cleaner: WikitextCleaner;
  private readonly stemFilter: StemCategoryFilter;

  constructor() {
    this.configLoader = new WikiDumpConfigLoader();
    this.streamParser = new WikiXmlStreamParser();
    this.cleaner = new WikitextCleaner();
    this.stemFilter = new StemCategoryFilter();
  }

  public async collect(
    input?: WikiDumpConfigInput,
    onProgress?: WikiDumpProgressCallback
  ): Promise<{
    totalProcessedPages: number;
    retainedArticles: number;
    totalEstimatedTokens: number;
    outputDir: string;
  }> {
    const config: WikiDumpConfig = this.configLoader.load(input);
    const writer = new ShardedWikiWriter(config.outputDir, config.shardSize);
    await writer.init();

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`🚀 Starting Wikipedia Dump Ingestion Engine...`);
    log(`Target Tokens  : ${(config.targetTokens / 1_000_000).toFixed(0)}M tokens`);
    log(`Category Filter: ${config.filterStemOnly ? 'STEM & Technical Only' : 'All Topics'}\n`);

    let downloadedBytes = 0;
    let inputStream: Readable;
    let isBz2 = true;

    if (config.localDumpPath && fs.existsSync(config.localDumpPath)) {
      log(`📖 Reading from local archive: "${config.localDumpPath}"`);
      inputStream = fs.createReadStream(config.localDumpPath);
      isBz2 = config.localDumpPath.endsWith('.bz2');
    } else {
      log(`🌐 Streaming from Wikimedia CDN: ${config.dumpUrl}`);
      log(`  ⏳ Connecting to Wikimedia servers...`);
      const response = await axios.get(config.dumpUrl, {
        responseType: 'stream',
        headers: {
          'User-Agent': 'WikipediaDumpCollector/1.0 (Educational Coding Assistant Subsystem)',
        },
      });
      log(`  ✅ Connected! Decompressing BZ2 stream on the fly and parsing pages...\n`);
      response.data.on('data', (chunk: Buffer) => {
        downloadedBytes += chunk.length;
      });
      inputStream = response.data;
      isBz2 = config.dumpUrl.endsWith('.bz2');
    }

    let processedCount = 0;
    let retainedCount = 0;
    let accumulatedTokens = 0;
    let skippedNonArticle = 0;
    let skippedRedirectDisambig = 0;
    let skippedNonStem = 0;
    let skippedShort = 0;

    const startTime = Date.now();
    let lastLogTime = Date.now();

    await this.streamParser.parseStream(inputStream, isBz2, async (rawPage) => {
      processedCount++;

      // 1. Only process Main Namespace (0)
      if (rawPage.namespace !== 0) {
        skippedNonArticle++;
        return;
      }

      // 2. Skip Redirects & Disambiguation pages
      if (rawPage.isRedirect || this.cleaner.isDisambiguationOrList(rawPage.title, rawPage.wikitext)) {
        skippedRedirectDisambig++;
        return;
      }

      // 3. Extract Categories
      const categories = this.cleaner.extractCategories(rawPage.wikitext);

      // 4. STEM Category Filtering (if enabled)
      if (config.filterStemOnly && !this.stemFilter.isStemArticle(rawPage.title, categories, rawPage.wikitext)) {
        skippedNonStem++;
        return;
      }

      // 5. Clean Wikitext to Markdown
      const cleanMarkdown = this.cleaner.cleanWikitext(rawPage.title, rawPage.wikitext);
      if (cleanMarkdown.length < config.minCharLength) {
        skippedShort++;
        return;
      }

      const wordCount = cleanMarkdown.split(/\s+/).filter(Boolean).length;
      const estimatedTokens = Math.ceil(cleanMarkdown.length / 4);

      const articleId = `wiki-${rawPage.id || rawPage.title.replace(/[^a-zA-Z0-9._-]/g, '_').toLowerCase()}`;
      const url = `https://en.wikipedia.org/wiki/${encodeURIComponent(rawPage.title.replace(/\s+/g, '_'))}`;

      const article: WikiDumpArticle = {
        id: articleId,
        source: 'wikipedia_dump',
        plugin: 'wikipedia',
        title: rawPage.title,
        url,
        language: 'English',
        text: cleanMarkdown,
        metadata: {
          articleId: rawPage.id,
          title: rawPage.title,
          charCount: cleanMarkdown.length,
          wordCount,
          estimatedTokens,
          categories,
          timestamp: rawPage.timestamp,
        },
      };

      await writer.appendArticle(article);
      retainedCount++;
      accumulatedTokens += estimatedTokens;

      const now = Date.now();
      if (retainedCount % 50 === 0 || processedCount % 500 === 0 || now - lastLogTime >= 3000) {
        lastLogTime = now;
        const elapsedSec = Math.max(1, (now - startTime) / 1000);
        const mbDownloaded = (downloadedBytes / (1024 * 1024)).toFixed(1);
        const mbRate = (downloadedBytes / (1024 * 1024) / elapsedSec).toFixed(2);
        const rate = (retainedCount / elapsedSec).toFixed(1);
        log(
          `  ⚡ [Stream Progress] Downloaded: ${mbDownloaded} MB (${mbRate} MB/s) | Scanned: ${processedCount.toLocaleString()} pages | Retained: ${retainedCount.toLocaleString()} STEM articles (~${(accumulatedTokens / 1_000_000).toFixed(2)}M tokens) [${rate} art/sec]`
        );
      }

      // Check termination conditions
      if (accumulatedTokens >= config.targetTokens || retainedCount >= config.maxArticles) {
        log(`\n🎯 Target token threshold reached (${(accumulatedTokens / 1_000_000).toFixed(2)}M tokens). Halting stream.`);
        return false; // Stop stream
      }
    });

    const finalized = await writer.finalize();

    log(`\n======================================================================`);
    log(`                📊 WIKIPEDIA DUMP INGESTION SUMMARY REPORT            `);
    log(`======================================================================`);
    log(`  Total XML Pages Scanned  : ${processedCount.toLocaleString()}`);
    log(`  Retained STEM Articles   : ${retainedCount.toLocaleString()}`);
    log(`  Skipped Non-Article Pages: ${skippedNonArticle.toLocaleString()}`);
    log(`  Skipped Redirects/Lists  : ${skippedRedirectDisambig.toLocaleString()}`);
    log(`  Skipped Non-STEM Topics  : ${skippedNonStem.toLocaleString()}`);
    log(`  Skipped Short Stubs      : ${skippedShort.toLocaleString()}`);
    log(`  Total Shards Written     : ${finalized.totalShards}`);
    log(`  Total Estimated Tokens   : ~${(accumulatedTokens / 1_000_000).toFixed(2)} Million tokens (~${accumulatedTokens.toLocaleString()} tokens)`);
    log(`  Output Directory         : "${finalized.outputDir}"`);
    log(`======================================================================\n`);

    return {
      totalProcessedPages: processedCount,
      retainedArticles: retainedCount,
      totalEstimatedTokens: accumulatedTokens,
      outputDir: finalized.outputDir,
    };
  }
}
