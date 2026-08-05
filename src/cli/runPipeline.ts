import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { parseCliArgs } from './args.js';
import { WebCrawler } from '../crawler/crawler.js';
import { ExtractionEngine } from '../engine/extractionEngine.js';
import { TransformationEngine } from '../engine/transformationEngine.js';
import { EmbeddingEngine } from '../engine/embeddingEngine.js';

import { GeneratorPlugin, GeneratorSchema } from '../plugins/generatorPlugin.js';
import { BookPlugin, BookSchema } from '../plugins/bookPlugin.js';
import { ArticlePlugin, ArticleSchema } from '../plugins/articlePlugin.js';

import { ArticleAdapter } from '../adapters/articleAdapter.js';
import { BookAdapter } from '../adapters/bookAdapter.js';
import { GeneratorAdapter } from '../adapters/generatorAdapter.js';

import { ParagraphChunker } from '../chunking/paragraphChunker.js';
import { FixedSizeChunker } from '../chunking/fixedSizeChunker.js';
import { SentenceChunker } from '../chunking/sentenceChunker.js';

import { OllamaEmbeddingProvider } from '../providers/ollamaEmbeddingProvider.js';
import { DocumentAdapter, Chunker } from '../types/embedding.js';

import { Transformer } from '../transformers/transformer.js';
import { BrandTransformer } from '../transformers/brandTransformer.js';
import { PowerTransformer } from '../transformers/powerTransformer.js';
import { PriceTransformer } from '../transformers/priceTransformer.js';
import { RatingTransformer } from '../transformers/ratingTransformer.js';
import { DateTransformer } from '../transformers/dateTransformer.js';
import { SlugTransformer } from '../transformers/slugTransformer.js';

import { FuelNormalizer } from '../transformers/fuelNormalizer.js';
import { ModelCleaner } from '../transformers/modelCleaner.js';
import { PowerCategoryTransformer } from '../transformers/powerCategoryTransformer.js';
import { AvailabilityTransformer } from '../transformers/availabilityTransformer.js';
import { UpcSanitizer } from '../transformers/upcSanitizer.js';
import { ReadingTimeTransformer } from '../transformers/readingTimeTransformer.js';
import { WordCountTransformer } from '../transformers/wordCountTransformer.js';
import { TagNormalizer } from '../transformers/tagNormalizer.js';
import { AuthorNormalizer } from '../transformers/authorNormalizer.js';
import { SummaryExcerptTransformer } from '../transformers/summaryExcerptTransformer.js';
import { DomainExtractor } from '../transformers/domainExtractor.js';
import { TimestampEnricher } from '../transformers/timestampEnricher.js';

/**
 * Resolves default configuration preset based on plugin name.
 */
function resolvePreset(pluginName?: string) {
  const normalized = (pluginName || 'generator').toLowerCase().replace(/plugin$/, '');

  switch (normalized) {
    case 'article':
    case 'blog':
    case 'dev':
      return {
        name: 'ArticlePlugin',
        plugin: new ArticlePlugin(),
        schema: ArticleSchema,
        adapter: new ArticleAdapter(),
        extractedOutput: 'output/articles.json',
        cleanedOutput: 'output/articles.cleaned.json',
        embeddingsOutput: 'output/articles.embeddings.json',
        defaultTransformers: [
          new AuthorNormalizer(),
          new DateTransformer(),
          new WordCountTransformer(),
          new ReadingTimeTransformer(),
          new TagNormalizer(),
          new SummaryExcerptTransformer(),
          new SlugTransformer(),
          new DomainExtractor(),
          new TimestampEnricher(),
        ],
      };

    case 'book':
    case 'books':
      return {
        name: 'BookPlugin',
        plugin: new BookPlugin(),
        schema: BookSchema,
        adapter: new BookAdapter(),
        extractedOutput: 'output/books.json',
        cleanedOutput: 'output/books.cleaned.json',
        embeddingsOutput: 'output/books.embeddings.json',
        defaultTransformers: [
          new PriceTransformer(),
          new RatingTransformer(),
          new AvailabilityTransformer(),
          new UpcSanitizer(),
          new SlugTransformer(),
          new DomainExtractor(),
          new TimestampEnricher(),
        ],
      };

    case 'generator':
    case 'generators':
    default:
      return {
        name: 'GeneratorPlugin',
        plugin: new GeneratorPlugin(),
        schema: GeneratorSchema,
        adapter: new GeneratorAdapter(),
        extractedOutput: 'output/generator.json',
        cleanedOutput: 'output/generator.cleaned.json',
        embeddingsOutput: 'output/generator.embeddings.json',
        defaultTransformers: [
          new BrandTransformer(),
          new ModelCleaner(),
          new FuelNormalizer(),
          new PowerTransformer(),
          new PowerCategoryTransformer(),
          new SlugTransformer(),
          new DomainExtractor(),
          new TimestampEnricher(),
        ],
      };
  }
}

/**
 * Resolves custom transformer pipeline array from string.
 */
function resolveTransformers(transformerArg: string | undefined, defaultList: Transformer<any>[]): Transformer<any>[] {
  if (!transformerArg) return defaultList;

  const names = transformerArg.toLowerCase().split(',').map((s) => s.trim().replace(/transformer$/, ''));
  const list: Transformer<any>[] = [];

  for (const name of names) {
    switch (name) {
      case 'brand': list.push(new BrandTransformer()); break;
      case 'power': list.push(new PowerTransformer()); break;
      case 'price': list.push(new PriceTransformer()); break;
      case 'rating': list.push(new RatingTransformer()); break;
      case 'date': list.push(new DateTransformer()); break;
      case 'slug': list.push(new SlugTransformer()); break;
      case 'fuel': list.push(new FuelNormalizer()); break;
      case 'model': list.push(new ModelCleaner()); break;
      case 'powercategory': list.push(new PowerCategoryTransformer()); break;
      case 'availability': list.push(new AvailabilityTransformer()); break;
      case 'upc': list.push(new UpcSanitizer()); break;
      case 'readingtime': list.push(new ReadingTimeTransformer()); break;
      case 'wordcount': list.push(new WordCountTransformer()); break;
      case 'tags': list.push(new TagNormalizer()); break;
      case 'author': list.push(new AuthorNormalizer()); break;
      case 'excerpt': list.push(new SummaryExcerptTransformer()); break;
      case 'domain': list.push(new DomainExtractor()); break;
      case 'timestamp': list.push(new TimestampEnricher()); break;
      default: console.warn(`⚠️ Unknown transformer name "${name}"`);
    }
  }

  return list.length > 0 ? list : defaultList;
}

/**
 * Full 4-Stage End-to-End Data Pipeline Runner
 * Command: npm run pipeline -- --seed=https://developer.mozilla.org/en-US/docs/Web/JavaScript --plugin=article
 */
async function main() {
  const cliArgs = parseCliArgs();

  // 1. Configuration & Presets
  const seedUrl = cliArgs.seed || cliArgs.positional[0] || 'https://www.sumecfirman.com/';
  const maxDepth = cliArgs.depth !== undefined ? cliArgs.depth : 3;
  const maxPages = cliArgs.maxPages !== undefined ? cliArgs.maxPages : 30;

  const preset = resolvePreset(cliArgs.plugin);
  const transformers = resolveTransformers(cliArgs.transformers, preset.defaultTransformers);

  const extractedFile = cliArgs.output || preset.extractedOutput;
  let cleanedFile = extractedFile.includes('.')
    ? extractedFile.slice(0, extractedFile.lastIndexOf('.')) + '.cleaned.json'
    : preset.cleanedOutput;

  let embeddingsFile = extractedFile.includes('.')
    ? extractedFile.slice(0, extractedFile.lastIndexOf('.')) + '.embeddings.json'
    : preset.embeddingsOutput;

  console.log('==================================================');
  console.log('🚀 RUNNING 4-STAGE DATA PIPELINE');
  console.log(`Seed URL     : ${seedUrl}`);
  console.log(`Plugin       : ${preset.name}`);
  console.log(`Transformers : ${transformers.map((t) => t.name).join(' -> ')}`);
  console.log(`Max Depth    : ${maxDepth} | Max Pages: ${maxPages}`);
  console.log('==================================================\n');

  // Auto-detect subpath scoping if seed contains a deep path (e.g. /en-US/docs/Web/JavaScript)
  let autoScoped = false;
  try {
    const u = new URL(seedUrl);
    autoScoped = u.pathname.length > 1;
  } catch {}
  const scopedPathOnly = cliArgs.scopedPath !== undefined ? cliArgs.scopedPath : autoScoped;

  // 🕷️ STAGE 1: WEB CRAWLER
  console.log('🕷️ STAGE 1: RUNNING WEB CRAWLER...');
  if (scopedPathOnly) {
    console.log(`🎯 Subpath Scoping ACTIVE: Restricting crawl to "${seedUrl}" prefix.`);
  }

  const crawler = new WebCrawler({
    seedUrls: [seedUrl],
    maxDepth,
    maxPages,
    concurrency: 5,
    requestDelay: 300,
    sameDomainOnly: true,
    scopedPathOnly,
    respectRobotsTxt: false,
    saveHtml: true,
  });

  await crawler.crawl();

  // Find latest crawl dataset
  const outputDir = path.join(process.cwd(), 'output');
  const files = await fs.readdir(outputDir);
  const crawlFiles = files.filter((f) => f.startsWith('crawl')).sort().reverse();
  const latestCrawlFile = crawlFiles[0] ? path.join(outputDir, crawlFiles[0]) : 'output/crawl.json';

  // ⚙️ STAGE 2: EXTRACTION ENGINE
  console.log(`\n⚙️ STAGE 2: RUNNING EXTRACTION ENGINE WITH ${preset.name.toUpperCase()}...`);
  const extractionEngine = new ExtractionEngine();
  await extractionEngine.run({
    input: latestCrawlFile,
    output: extractedFile,
    plugin: preset.plugin as any,
    schema: preset.schema as any,
  });

  // 🧹 STAGE 3: TRANSFORMATION ENGINE
  console.log('\n🧹 STAGE 3: RUNNING TRANSFORMATION ENGINE...');
  const transformEngine = new TransformationEngine();
  await transformEngine.run({
    input: extractedFile,
    output: cleanedFile,
    transformers,
  });

  // 🧠 STAGE 4: LOCAL EMBEDDING ENGINE
  console.log('\n🧠 STAGE 4: RUNNING LOCAL EMBEDDING ENGINE...');
  const chunkerName = (cliArgs.chunker || 'paragraph').toLowerCase();
  let chunker: Chunker;
  if (chunkerName === 'fixed') {
    chunker = new FixedSizeChunker({ chunkSize: 500, overlap: 50 });
  } else if (chunkerName === 'sentence') {
    chunker = new SentenceChunker({ sentencesPerChunk: 3 });
  } else {
    chunker = new ParagraphChunker();
  }

  const provider = new OllamaEmbeddingProvider({
    model: cliArgs.model || 'nomic-embed-text',
    host: cliArgs.host || 'http://127.0.0.1:11434',
  });

  const embeddingEngine = new EmbeddingEngine({
    input: cleanedFile,
    output: embeddingsFile,
    provider,
    adapter: preset.adapter,
    chunker,
  });

  await embeddingEngine.run();

  console.log('🎉 4-STAGE PIPELINE COMPLETED SUCCESSFULLY!');
  console.log('📁 Raw Crawl Dataset      : ' + latestCrawlFile);
  console.log('📁 Extracted Structured   : ' + extractedFile);
  console.log('📁 Cleaned Standardized   : ' + cleanedFile);
  console.log('📁 Vector Embeddings      : ' + embeddingsFile);
}

main().catch((err) => {
  console.error('❌ Execution error:', err);
  process.exit(1);
});
