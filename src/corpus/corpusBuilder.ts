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
    let currentEstimatedTokens = 0;
    const sourceCounts: Record<string, number> = {};
    const sourceChars: Record<string, number> = {};
    const sourceWords: Record<string, number> = {};
    const sourceTokens: Record<string, number> = {};
    const githubLangCounts: Record<string, number> = {};
    const githubLangTokens: Record<string, number> = {};
    const licenseCounts: Record<string, number> = {};
    const hash = crypto.createHash('sha256');

    let buffer: CorpusDocument[] = [];
    const batchSize = 500;

    const maxTotalTokens = this.config.maxTotalTokens;
    const sourceBudgets = this.config.sourceBudgets;
    const githubLanguageBudgets = this.config.githubLanguageBudgets;

    if (maxTotalTokens) {
      log(`🎯 Target Token Budget: ${(maxTotalTokens / 1_000_000).toLocaleString()} Million tokens (${maxTotalTokens.toLocaleString()})`);
    }

    const processDoc = async (doc: CorpusDocument): Promise<boolean> => {
      const docTokens = Math.ceil(doc.text.length / 4);
      const src = doc.source || 'unknown';

      // 1. Check Global Token Ceiling
      if (maxTotalTokens && currentEstimatedTokens + docTokens > maxTotalTokens) {
        log(`\n🛑 Reached global target token budget of ${(maxTotalTokens / 1_000_000).toLocaleString()}M tokens. Finalizing corpus...`);
        return false;
      }

      // 2. Check Per-Source Token Budget
      let resolvedSrcKey = src;
      if (sourceBudgets) {
        const lowerSrc = src.toLowerCase();
        for (const k of Object.keys(sourceBudgets)) {
          if (k.toLowerCase() === lowerSrc) {
            resolvedSrcKey = k;
            break;
          }
        }
        if (sourceBudgets[resolvedSrcKey]) {
          const currentSrcTokens = sourceTokens[resolvedSrcKey] || 0;
          if (currentSrcTokens + docTokens > sourceBudgets[resolvedSrcKey]) {
            return true; // Skip this doc, continue scanning other sources
          }
        }
      }

      // 3. Check GitHub Language Budget
      let resolvedLangKey = 'Unknown';
      if (src.toLowerCase() === 'github' && githubLanguageBudgets) {
        const rawLang = String(doc.language || (doc.metadata && (doc.metadata.language || doc.metadata.lang)) || 'Unknown');
        resolvedLangKey = rawLang;
        const lowerLang = rawLang.toLowerCase().replace(/[^a-z0-9+#]/g, '');

        for (const k of Object.keys(githubLanguageBudgets)) {
          const normalizedK = k.toLowerCase().replace(/[^a-z0-9+#]/g, '');
          if (normalizedK === lowerLang || (lowerLang === 'c#' && normalizedK === 'csharp') || (lowerLang === 'csharp' && normalizedK === 'c#')) {
            resolvedLangKey = k;
            break;
          }
        }

        if (githubLanguageBudgets[resolvedLangKey]) {
          const currentLangTokens = githubLangTokens[resolvedLangKey] || 0;
          if (currentLangTokens + docTokens > githubLanguageBudgets[resolvedLangKey]) {
            return true; // Skip this doc, continue scanning other languages
          }
        }
      }

      totalDocumentsConverted++;
      totalChars += doc.text.length;
      currentEstimatedTokens += docTokens;
      
      // Fast zero-allocation word count
      let docWordCount = 0;
      let inWord = false;
      const textLen = doc.text.length;
      for (let i = 0; i < textLen; i++) {
        if (doc.text.charCodeAt(i) <= 32) {
          inWord = false;
        } else if (!inWord) {
          inWord = true;
          docWordCount++;
        }
      }
      totalWords += docWordCount;

      sourceCounts[resolvedSrcKey] = (sourceCounts[resolvedSrcKey] || 0) + 1;
      sourceChars[resolvedSrcKey] = (sourceChars[resolvedSrcKey] || 0) + doc.text.length;
      sourceWords[resolvedSrcKey] = (sourceWords[resolvedSrcKey] || 0) + docWordCount;
      sourceTokens[resolvedSrcKey] = (sourceTokens[resolvedSrcKey] || 0) + docTokens;
      perPluginCount[resolvedSrcKey] = (perPluginCount[resolvedSrcKey] || 0) + 1;

      if (src.toLowerCase() === 'github') {
        githubLangCounts[resolvedLangKey] = (githubLangCounts[resolvedLangKey] || 0) + 1;
        githubLangTokens[resolvedLangKey] = (githubLangTokens[resolvedLangKey] || 0) + docTokens;
      }

      const lic = String((doc.metadata && (doc.metadata.license || doc.metadata.licenseType)) || 'unknown');
      licenseCounts[lic] = (licenseCounts[lic] || 0) + 1;

      hash.update(JSON.stringify(doc) + '\n');
      buffer.push(doc);

      if (buffer.length >= batchSize) {
        await this.writer.writeDocuments(buffer, outputPath);
        buffer = [];
      }

      return true;
    };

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
      outerLoop: for (const datasetFile of datasetFiles) {
        log(`\nLoading ${datasetFile.filename}...`);
        for await (const rawRecord of this.pipeline.stream(datasetFile.filePath)) {
          totalRecordsRead++;
          const batchResult = this.engine.transformBatch([rawRecord], datasetFile.sourceName, log);
          totalRecordsSkipped += batchResult.skippedCount;

          if (batchResult.documents.length > 0) {
            for (const doc of batchResult.documents) {
              const shouldContinue = await processDoc(doc);
              if (!shouldContinue) {
                break outerLoop;
              }
            }
          }
        }
      }
    } else {
      // Input is deduplicated.jsonl or single pre-formatted JSONL file
      for await (const doc of this.pipeline.stream(inputPath)) {
        totalRecordsRead++;
        const shouldContinue = await processDoc(doc);
        if (!shouldContinue) {
          break;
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
    const totalEstimatedTokens = currentEstimatedTokens;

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

    const sourcesBreakdown: Record<string, { count: number; percentage: number; characters: number; words: number; estimatedTokens: number; characterPercentage: number; wordPercentage: number }> = {};
    for (const [srcName, cnt] of Object.entries(sourceCounts)) {
      const pct = totalDocumentsConverted > 0 ? Math.round((cnt / totalDocumentsConverted) * 10000) / 100 : 0;
      const chars = sourceChars[srcName] || 0;
      const words = sourceWords[srcName] || 0;
      const tokens = sourceTokens[srcName] || 0;
      const charPct = totalChars > 0 ? Math.round((chars / totalChars) * 10000) / 100 : 0;
      const wordPct = totalWords > 0 ? Math.round((words / totalWords) * 10000) / 100 : 0;
      sourcesBreakdown[srcName] = { count: cnt, percentage: pct, characters: chars, words: words, estimatedTokens: tokens, characterPercentage: charPct, wordPercentage: wordPct };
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

  /**
   * Assembles split train, validation, and test source datasets into final master training artifacts.
   *
   * @param splitDir Path to split directory (default 'output/split')
   * @param finalDir Path to final output directory (default 'output/final')
   * @param onProgress Logging callback
   */
  public async assembleFinalCorpus(
    splitDir = 'output/split',
    finalDir = 'output/final',
    onProgress?: CorpusProgressCallback
  ): Promise<{
    trainDocs: number;
    trainTokens: number;
    valDocs: number;
    valTokens: number;
    testDocs: number;
    testTokens: number;
    totalDocs: number;
    totalTokens: number;
  }> {
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`======================================================`);
    log(`          🏛️ FINAL CORPUS ASSEMBLY ENGINE             `);
    log(`======================================================`);
    log(`Input Split Dir : "${splitDir}"`);
    log(`Output Final Dir: "${finalDir}"`);

    await fs.mkdir(finalDir, { recursive: true });

    const partitions = ['train', 'validation', 'test'] as const;
    const partitionMetrics: Record<string, { docs: number; tokens: number; chars: number; words: number }> = {
      train: { docs: 0, tokens: 0, chars: 0, words: 0 },
      validation: { docs: 0, tokens: 0, chars: 0, words: 0 },
      test: { docs: 0, tokens: 0, chars: 0, words: 0 },
    };

    for (const part of partitions) {
      const partDir = path.join(splitDir, part);
      const outJsonlPath = path.join(finalDir, `${part}.jsonl`);
      const outTxtPath = path.join(finalDir, `${part}.txt`);

      log(`\nAssembling "${part}" partition...`);
      await fs.mkdir(finalDir, { recursive: true });

      const jsonlStream = (await import('node:fs')).createWriteStream(outJsonlPath, { flags: 'w', encoding: 'utf-8' });
      const txtStream = (await import('node:fs')).createWriteStream(outTxtPath, { flags: 'w', encoding: 'utf-8' });

      if (await fs.stat(partDir).then(() => true).catch(() => false)) {
        const files = (await fs.readdir(partDir)).filter((f) => f.endsWith('.jsonl'));
        for (const file of files) {
          const filePath = path.join(partDir, file);
          const fStream = (await import('node:fs')).createReadStream(filePath, { encoding: 'utf-8' });
          const rl = (await import('node:readline')).createInterface({ input: fStream, crlfDelay: Infinity });

          for await (const line of rl) {
            const trimmed = line.trim();
            if (!trimmed) continue;

            if (!jsonlStream.write(trimmed + '\n')) {
              await new Promise<void>((resolve) => jsonlStream.once('drain', resolve));
            }
            partitionMetrics[part].docs++;

            try {
              const doc: CorpusDocument = JSON.parse(trimmed);
              const text = doc.text || '';
              const tokens = typeof doc.metadata?.estimatedTokens === 'number' && doc.metadata.estimatedTokens > 0
                ? doc.metadata.estimatedTokens
                : Math.max(1, Math.round(text.length / 4.0));

              partitionMetrics[part].tokens += tokens;
              partitionMetrics[part].chars += text.length;
              partitionMetrics[part].words += (text.match(/\s+/g) || []).length + 1;

              if (!txtStream.write(`<|startofdoc|>\n${text}\n<|endofdoc|>\n\n`)) {
                await new Promise<void>((resolve) => txtStream.once('drain', resolve));
              }
            } catch {
              if (!txtStream.write(`<|startofdoc|>\n${trimmed}\n<|endofdoc|>\n\n`)) {
                await new Promise<void>((resolve) => txtStream.once('drain', resolve));
              }
            }
          }
        }
      }

      await new Promise<void>((resolve) => jsonlStream.end(() => resolve()));
      await new Promise<void>((resolve) => txtStream.end(() => resolve()));

      log(`  ✅ Assembled "${part}": ${partitionMetrics[part].docs.toLocaleString()} docs (~${(partitionMetrics[part].tokens / 1_000_000).toFixed(2)}M tokens) -> "${outJsonlPath}" & "${outTxtPath}"`);
    }

    const totalDocs = partitionMetrics.train.docs + partitionMetrics.validation.docs + partitionMetrics.test.docs;
    const totalTokens = partitionMetrics.train.tokens + partitionMetrics.validation.tokens + partitionMetrics.test.tokens;

    const masterManifest = {
      corpusVersion: '1.0.0',
      assembledAt: new Date().toISOString(),
      totalDocuments: totalDocs,
      totalEstimatedTokens: totalTokens,
      partitions: {
        train: {
          documents: partitionMetrics.train.docs,
          estimatedTokens: partitionMetrics.train.tokens,
          jsonl: path.join(finalDir, 'train.jsonl'),
          txt: path.join(finalDir, 'train.txt'),
        },
        validation: {
          documents: partitionMetrics.validation.docs,
          estimatedTokens: partitionMetrics.validation.tokens,
          jsonl: path.join(finalDir, 'validation.jsonl'),
          txt: path.join(finalDir, 'validation.txt'),
        },
        test: {
          documents: partitionMetrics.test.docs,
          estimatedTokens: partitionMetrics.test.tokens,
          jsonl: path.join(finalDir, 'test.jsonl'),
          txt: path.join(finalDir, 'test.txt'),
        },
      },
    };

    const manifestPath = path.join(finalDir, 'corpus_manifest.json');
    await fs.writeFile(manifestPath, JSON.stringify(masterManifest, null, 2), 'utf-8');

    log(`\n======================================================`);
    log(`         🎉 FINAL CORPUS RELEASE SUMMARY              `);
    log(`======================================================`);
    log(`Master Total Documents : ${totalDocs.toLocaleString()}`);
    log(`Master Total Tokens    : ~${(totalTokens / 1_000_000).toFixed(2)}M tokens (~${totalTokens.toLocaleString()})`);
    log(`  • Train              : ${partitionMetrics.train.docs.toLocaleString()} docs (~${(partitionMetrics.train.tokens / 1_000_000).toFixed(2)}M tokens)`);
    log(`  • Validation         : ${partitionMetrics.validation.docs.toLocaleString()} docs (~${(partitionMetrics.validation.tokens / 1_000_000).toFixed(2)}M tokens)`);
    log(`  • Test               : ${partitionMetrics.test.docs.toLocaleString()} docs (~${(partitionMetrics.test.tokens / 1_000_000).toFixed(2)}M tokens)`);
    log(`======================================================`);
    log(`Manifest saved to "${manifestPath}"\n`);

    return {
      trainDocs: partitionMetrics.train.docs,
      trainTokens: partitionMetrics.train.tokens,
      valDocs: partitionMetrics.validation.docs,
      valTokens: partitionMetrics.validation.tokens,
      testDocs: partitionMetrics.test.docs,
      testTokens: partitionMetrics.test.tokens,
      totalDocs,
      totalTokens,
    };
  }
}

