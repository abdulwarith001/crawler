import crypto from 'node:crypto';
import path from 'node:path';
import fs from 'node:fs/promises';
import { AdapterRegistry } from './adapters/adapterRegistry.js';
import { CorpusAdapter } from './adapters/adapterInterface.js';
import { CorpusConfig, CorpusConfigInput } from './config/corpusConfig.js';
import { CorpusConfigLoader } from './config/corpusConfigLoader.js';
import { CorpusReader } from './storage/reader.js';
import { CorpusWriter } from './storage/writer.js';
import { CorpusEngine, CorpusEngineMetrics, CorpusProgressCallback } from './engine/corpusEngine.js';
import { CorpusPipeline } from './engine/corpusPipeline.js';
import { CorpusDocument } from './types/index.js';

// Default Plugin Adapters
import { GitHubAdapter } from './adapters/githubAdapter.js';
import { DocsAdapter } from './adapters/docsAdapter.js';
import { StackOverflowAdapter } from './adapters/stackoverflowAdapter.js';
import { WikipediaAdapter } from './adapters/wikipediaAdapter.js';
import { BooksAdapter } from './adapters/booksAdapter.js';
import { RedditAdapter } from './adapters/redditAdapter.js';
import { CommonCrawlAdapter } from './adapters/commonCrawlAdapter.js';
import { DevDocsAdapter } from './adapters/devdocsAdapter.js';
import { CompetitiveProgrammingAdapter } from './adapters/cpAdapter.js';

export interface CorpusBuildResult extends CorpusEngineMetrics {
  outputCorpusPath: string;
  durationMs: number;
}

/**
 * Generic CorpusBuilder Orchestrator & Official Release Stage API:
 * Consumes output/deduplicated/deduplicated.jsonl (or validated input),
 * writes the final immutable release corpus (corpus.jsonl),
 * and emits release metadata artifacts (manifest.json, statistics.json, source_breakdown.json, license_report.json, corpus_hash.txt).
 */
export class CorpusBuilder {
  private readonly config: CorpusConfig;
  private readonly registry: AdapterRegistry;
  private readonly reader: CorpusReader;
  private readonly writer: CorpusWriter;
  private readonly engine: CorpusEngine;
  private readonly pipeline: CorpusPipeline;

  constructor(inputConfig?: CorpusConfigInput, customRegistry?: AdapterRegistry) {
    const configLoader = new CorpusConfigLoader();
    this.config = configLoader.load(inputConfig);
    this.registry = customRegistry || new AdapterRegistry();

    // Auto-register default plugin adapters if custom registry not provided
    if (!customRegistry) {
      this.registerDefaultAdapters();
    }

    this.reader = new CorpusReader();
    this.writer = new CorpusWriter();
    this.engine = new CorpusEngine(this.registry, this.config);
    this.pipeline = new CorpusPipeline(this.reader);
  }

  /**
   * Auto-registers default plugin adapters.
   */
  private registerDefaultAdapters(): void {
    this.registry.registerAdapter(new GitHubAdapter());
    this.registry.registerAdapter(new DocsAdapter());
    this.registry.registerAdapter(new StackOverflowAdapter());
    this.registry.registerAdapter(new WikipediaAdapter());
    this.registry.registerAdapter(new BooksAdapter());
    this.registry.registerAdapter(new RedditAdapter());
    this.registry.registerAdapter(new CommonCrawlAdapter());
    this.registry.registerAdapter(new DevDocsAdapter());
    this.registry.registerAdapter(new CompetitiveProgrammingAdapter());
  }

  /**
   * Registers a new custom CorpusAdapter.
   *
   * @param adapter CorpusAdapter instance
   */
  public registerAdapter(adapter: CorpusAdapter): void {
    this.registry.registerAdapter(adapter);
  }

  /**
   * Builds the generic training corpus release bundle.
   *
   * @param inputPath Path to deduplicated JSONL file or validated directory (default 'output/deduplicated/deduplicated.jsonl')
   * @param outputPath Path to output corpus JSONL file (default 'output/corpus/corpus.jsonl')
   * @param onProgress Logging progress callback
   * @returns CorpusBuildResult object
   */
  public async buildCorpus(
    inputPath = this.config.dedupInputPath,
    outputPath = this.config.outputCorpusPath,
    onProgress?: CorpusProgressCallback
  ): Promise<CorpusBuildResult> {
    const startTime = Date.now();
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`Starting Official Corpus Release Stage...`);
    log(`Input: "${inputPath}"`);

    // Initialize output file (overwriting previous corpus)
    await this.writer.initCorpusFile(outputPath);

    let totalRecordsRead = 0;
    let totalDocumentsConverted = 0;
    let totalRecordsSkipped = 0;
    const perPluginCount: Record<string, number> = {};

    let totalChars = 0;
    let totalWords = 0;
    const sourceCounts: Record<string, number> = {};
    const sourceChars: Record<string, number> = {};
    const sourceWords: Record<string, number> = {};
    const licenseCounts: Record<string, number> = {};
    const hash = crypto.createHash('sha256');

    let buffer: CorpusDocument[] = [];
    const batchSize = 500;

    // Check if input is single JSONL file (deduplicated.jsonl) or directory of files
    let isDirectory = false;
    try {
      const stat = await fs.stat(inputPath);
      isDirectory = stat.isDirectory();
    } catch {
      isDirectory = false;
    }

    if (isDirectory) {
      const datasetFiles = await this.pipeline.discover(inputPath);
      for (const datasetFile of datasetFiles) {
        log(`\nLoading ${datasetFile.filename}...`);
        for await (const rawRecord of this.pipeline.stream(datasetFile.filePath)) {
          totalRecordsRead++;
          const batchResult = this.engine.transformBatch([rawRecord], datasetFile.sourceName, log);
          totalRecordsSkipped += batchResult.skippedCount;

          if (batchResult.documents.length > 0) {
            for (const doc of batchResult.documents) {
              totalDocumentsConverted++;
              totalChars += doc.text.length;
              totalWords += doc.text.split(/\s+/).filter(Boolean).length;

              const src = doc.source || 'unknown';
              const docWordCount = doc.text.split(/\s+/).filter(Boolean).length;
              sourceCounts[src] = (sourceCounts[src] || 0) + 1;
              sourceChars[src] = (sourceChars[src] || 0) + doc.text.length;
              sourceWords[src] = (sourceWords[src] || 0) + docWordCount;

              const lic = String((doc.metadata && (doc.metadata.license || doc.metadata.licenseType)) || 'unknown');
              licenseCounts[lic] = (licenseCounts[lic] || 0) + 1;

              hash.update(JSON.stringify(doc) + '\n');
              buffer.push(doc);

              if (buffer.length >= batchSize) {
                await this.writer.writeDocuments(buffer, outputPath);
                buffer = [];
              }
            }
          }
        }
      }
    } else {
      // Input is deduplicated.jsonl or single pre-formatted JSONL file
      for await (const doc of this.pipeline.stream(inputPath)) {
        totalRecordsRead++;
        totalDocumentsConverted++;
        totalChars += doc.text.length;
        totalWords += doc.text.split(/\s+/).filter(Boolean).length;

        const src = doc.source || 'unknown';
        const docWordCount = doc.text.split(/\s+/).filter(Boolean).length;
        sourceCounts[src] = (sourceCounts[src] || 0) + 1;
        sourceChars[src] = (sourceChars[src] || 0) + doc.text.length;
        sourceWords[src] = (sourceWords[src] || 0) + docWordCount;
        perPluginCount[src] = (perPluginCount[src] || 0) + 1;

        const lic = String((doc.metadata && (doc.metadata.license || doc.metadata.licenseType)) || 'unknown');
        licenseCounts[lic] = (licenseCounts[lic] || 0) + 1;

        hash.update(JSON.stringify(doc) + '\n');
        buffer.push(doc);

        if (buffer.length >= batchSize) {
          await this.writer.writeDocuments(buffer, outputPath);
          buffer = [];
        }
      }
    }

    // Flush remaining buffer
    if (buffer.length > 0) {
      await this.writer.writeDocuments(buffer, outputPath);
      buffer = [];
    }

    const sha256Hex = hash.digest('hex');
    const outputDir = path.dirname(outputPath);
    const totalEstimatedTokens = Math.ceil(totalChars / 4);

    // Emit official release metadata bundle
    await this.writer.writeManifest(
      {
        version: '1.0.0',
        releaseTimestamp: new Date().toISOString(),
        corpusFile: path.basename(outputPath),
        totalDocuments: totalDocumentsConverted,
        totalEstimatedTokens,
        sha256: sha256Hex,
        status: 'IMMUTABLE_RELEASE',
      },
      outputDir
    );

    await this.writer.writeStatistics(
      {
        totalDocuments: totalDocumentsConverted,
        totalCharacters: totalChars,
        totalWords: totalWords,
        totalEstimatedTokens,
        averageDocumentCharacters: totalDocumentsConverted > 0 ? Math.round(totalChars / totalDocumentsConverted) : 0,
        averageDocumentWords: totalDocumentsConverted > 0 ? Math.round(totalWords / totalDocumentsConverted) : 0,
        averageDocumentTokens: totalDocumentsConverted > 0 ? Math.round(totalEstimatedTokens / totalDocumentsConverted) : 0,
      },
      outputDir
    );

    const sourcesBreakdown: Record<string, { count: number; percentage: number; characters: number; words: number; characterPercentage: number; wordPercentage: number }> = {};
    for (const [srcName, cnt] of Object.entries(sourceCounts)) {
      const pct = totalDocumentsConverted > 0 ? Math.round((cnt / totalDocumentsConverted) * 10000) / 100 : 0;
      const chars = sourceChars[srcName] || 0;
      const words = sourceWords[srcName] || 0;
      const charPct = totalChars > 0 ? Math.round((chars / totalChars) * 10000) / 100 : 0;
      const wordPct = totalWords > 0 ? Math.round((words / totalWords) * 10000) / 100 : 0;
      sourcesBreakdown[srcName] = { count: cnt, percentage: pct, characters: chars, words: words, characterPercentage: charPct, wordPercentage: wordPct };
    }
    await this.writer.writeSourceBreakdown({ sources: sourcesBreakdown }, outputDir);
    await this.writer.writeLicenseReport({ licenses: licenseCounts }, outputDir);
    await this.writer.writeCorpusHash(sha256Hex, outputDir);

    const durationMs = Date.now() - startTime;
    log(`\nCorpus Release Complete:`);
    log(`Total Documents        : ${totalDocumentsConverted.toLocaleString()}`);
    log(`Total Characters       : ${totalChars.toLocaleString()}`);
    log(`Total Words            : ${totalWords.toLocaleString()}`);
    log(`Total Estimated Tokens : ~${(totalEstimatedTokens / 1_000_000).toFixed(2)} Million tokens (~${totalEstimatedTokens.toLocaleString()})`);
    log(`Corpus File            : "${outputPath}"`);
    log(`SHA-256 Hash           : ${sha256Hex}`);
    log(`Release Bundle         : "${outputDir}" (manifest.json, statistics.json, source_breakdown.json, license_report.json, corpus_hash.txt)`);

    return {
      totalRecordsRead,
      totalDocumentsConverted,
      totalRecordsSkipped,
      perPluginCount,
      outputCorpusPath: outputPath,
      durationMs,
    };
  }
}
