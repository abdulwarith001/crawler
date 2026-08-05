export * from './types/index.js';
export * from './types/extraction.js';
export * from './types/transformation.js';
export * from './types/embedding.js';
export * from './types/search.js';
export * from './adapters/documentAdapter.js';

export * from './chunking/chunker.js';
export * from './providers/embeddingProvider.js';
export * from './cache/cache.js';
export * from './storage/embeddingReader.js';
export * from './storage/embeddingWriter.js';
export * from './similarity/similarity.js';
export * from './ranking/ranker.js';
export * from './ranking/rankingSignal.js';
export * from './ranking/cosineSimilaritySignal.js';
export * from './ranking/titleMatchSignal.js';
export * from './ranking/tagMatchSignal.js';
export * from './ranking/hybridScorer.js';
export * from './deduplication/deduplicator.js';
export * from './formatters/formatter.js';

export * from './metrics/metrics.js';
export * from './snippets/snippets.js';
export * from './evaluation/evaluator.js';
export * from './cache/queryCache.js';
export * from './corpus/textCleaner.js';
export * from './corpus/documentFormatter.js';
export * from './corpus/corpusStatistics.js';
export * from './corpus/corpusWriter.js';
export * from './corpus/corpusBuilder.js';
export * from './filters/metadataFilter.js';
export * from './engine/embeddingEngine.js';






export * from './engine/vectorSearchEngine.js';











export * from './crawler/queue.js';
export * from './crawler/scheduler.js';
export * from './crawler/worker.js';
export * from './crawler/crawler.js';
export * from './network/fetcher.js';
export * from './network/robots.js';
export * from './network/rateLimiter.js';
export * from './parser/urlNormalizer.js';
export * from './parser/linkExtractor.js';
export * from './storage/storage.js';
export * from './storage/jsonStorage.js';
export * from './storage/jsonReader.js';
export * from './storage/jsonWriter.js';
export * from './storage/jsonlStream.js';
export * from './validation/schemas.js';
export * from './plugins/plugin.js';
export * from './plugins/generatorPlugin.js';
export * from './plugins/bookPlugin.js';
export * from './plugins/articlePlugin.js';
export * from './engine/pipeline.js';
export * from './engine/extractionEngine.js';

export * from './transformers/transformer.js';
export * from './transformers/brandTransformer.js';
export * from './transformers/powerTransformer.js';
export * from './transformers/priceTransformer.js';
export * from './transformers/ratingTransformer.js';
export * from './transformers/dateTransformer.js';
export * from './transformers/slugTransformer.js';

export * from './transformers/fuelNormalizer.js';
export * from './transformers/modelCleaner.js';
export * from './transformers/powerCategoryTransformer.js';
export * from './transformers/availabilityTransformer.js';
export * from './transformers/upcSanitizer.js';
export * from './transformers/readingTimeTransformer.js';
export * from './transformers/wordCountTransformer.js';
export * from './transformers/tagNormalizer.js';
export * from './transformers/authorNormalizer.js';
export * from './transformers/summaryExcerptTransformer.js';
export * from './transformers/domainExtractor.js';
export * from './transformers/timestampEnricher.js';

export * from './engine/transformationPipeline.js';
export * from './engine/transformationEngine.js';


import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { WebCrawler } from './crawler/crawler.js';
import { ExtractionEngine } from './engine/extractionEngine.js';
import { TransformationEngine } from './engine/transformationEngine.js';
import { GeneratorPlugin, GeneratorSchema } from './plugins/generatorPlugin.js';
import { BrandTransformer } from './transformers/brandTransformer.js';
import { PowerTransformer } from './transformers/powerTransformer.js';
import { SlugTransformer } from './transformers/slugTransformer.js';

// Executable entry point demonstration (3-Stage Data Pipeline: Crawl -> Extract -> Transform)
if (process.argv[1] && (process.argv[1].endsWith('index.ts') || process.argv[1].endsWith('index.js'))) {
  async function runFullPipeline() {
    // 🕷️ STAGE 1: WEB CRAWLER
    console.log('🕷️ STAGE 1: RUNNING WEB CRAWLER...');
    const crawler = new WebCrawler({
      seedUrls: ['https://www.sumecfirman.com/'],
      maxDepth: 2,
      maxPages: 10,
      concurrency: 2,
      requestDelay: 300,
      sameDomainOnly: true,
      respectRobotsTxt: false,
      saveHtml: true,
    });

    await crawler.crawl();

    // Find the latest crawl JSON file in output directory
    const outputDir = path.join(process.cwd(), 'output');
    const files = await fs.readdir(outputDir);
    const crawlFiles = files.filter((f) => f.startsWith('crawl')).sort().reverse();
    const latestCrawlFile = crawlFiles[0] ? path.join(outputDir, crawlFiles[0]) : 'output/crawl.json';

    // ⚙️ STAGE 2: EXTRACTION ENGINE
    console.log('\n⚙️ STAGE 2: RUNNING EXTRACTION ENGINE WITH GENERATORPLUGIN...');
    const generatorEngine = new ExtractionEngine();
    await generatorEngine.run({
      input: latestCrawlFile,
      output: 'output/generator.json',
      plugin: new GeneratorPlugin(),
      schema: GeneratorSchema,
    });

    // 🧹 STAGE 3: TRANSFORMATION ENGINE
    console.log('\n🧹 STAGE 3: RUNNING TRANSFORMATION ENGINE...');
    const transformEngine = new TransformationEngine();
    await transformEngine.run({
      input: 'output/generator.json',
      output: 'output/generator.cleaned.json',
      transformers: [
        new BrandTransformer(),
        new PowerTransformer(),
        new SlugTransformer(),
      ],
    });

    console.log('🎉 3-STAGE PIPELINE COMPLETED SUCCESSFULLY!');
    console.log('📁 Raw Crawl Dataset      : ' + latestCrawlFile);
    console.log('📁 Extracted Structured   : output/generator.json');
    console.log('📁 Cleaned Standardized   : output/generator.cleaned.json');
  }

  runFullPipeline().catch((err) => {
    console.error('❌ Execution error:', err);
  });
}
