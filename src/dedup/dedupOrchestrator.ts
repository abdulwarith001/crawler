import fs from 'node:fs';
import path from 'node:path';
import { DedupConfig, DedupConfigInput } from './config/dedupConfig.js';
import { DedupConfigLoader } from './config/dedupConfigLoader.js';
import { StrategyRegistry } from './strategies/strategyRegistry.js';
import { ExactHashStrategy } from './strategies/exactHashStrategy.js';
import { NormalizedHashStrategy } from './strategies/normalizedHashStrategy.js';
import { SimHashStrategy } from './strategies/simHashStrategy.js';
import { MinHashLshStrategy } from './strategies/minHashLshStrategy.js';
import { CodeSimilarityStrategy } from './strategies/codeSimilarityStrategy.js';
import { QualityScorer } from './engine/qualityScorer.js';
import { DedupReader } from './storage/dedupReader.js';
import { DedupWriter } from './storage/dedupWriter.js';
import { DedupEngine } from './engine/dedupEngine.js';
import { DedupPipeline } from './engine/dedupPipeline.js';
import { DedupReport } from './types/index.js';
import { CorpusDocument } from '../corpus/types/index.js';

export type DedupProgressCallback = (message: string) => void;

/**
 * Master Deduplication Orchestrator & Facade API:
 * Auto-registers all 5 deduplication strategies, streams corpus.jsonl,
 * filters duplicates while preserving highest-quality documents, and outputs deduplicated.jsonl and duplicates_removed.json report.
 */
export class DedupOrchestrator {
  private readonly config: DedupConfig;
  private readonly registry: StrategyRegistry;
  private readonly qualityScorer: QualityScorer;
  private readonly reader: DedupReader;
  private readonly writer: DedupWriter;
  private readonly engine: DedupEngine;
  private readonly pipeline: DedupPipeline;

  constructor(inputConfig?: DedupConfigInput, customRegistry?: StrategyRegistry) {
    const configLoader = new DedupConfigLoader();
    this.config = configLoader.load(inputConfig);
    this.registry = customRegistry || new StrategyRegistry();

    // Auto-register default 5 deduplication strategies if custom registry not provided
    if (!customRegistry) {
      this.registerDefaultStrategies();
    }

    this.qualityScorer = new QualityScorer();
    this.reader = new DedupReader();
    this.writer = new DedupWriter();
    this.engine = new DedupEngine(this.registry, this.qualityScorer);
    this.pipeline = new DedupPipeline(this.reader);
  }

  /**
   * Auto-registers default 2-tier deduplication strategies:
   * 1. Cross-Source Global Tier: Exact & Normalized Hash (high-confidence duplicate detection)
   * 2. Within-Source Domain Tier: Specialized SimHash, MinHash LSH, and Code AST Clone detection
   */
  private registerDefaultStrategies(): void {
    // Tier 1: Global Cross-Source High-Confidence Deduplication (All sources)
    this.registry.registerGlobalStrategy(new ExactHashStrategy());
    this.registry.registerGlobalStrategy(new NormalizedHashStrategy());

    // Tier 2: Within-Source Specialized Domain Deduplication
    const simHash = new SimHashStrategy(this.config.simHashMaxHammingDistance, this.config.shingleSize);
    const minHash = new MinHashLshStrategy(
      this.config.minHashJaccardThreshold,
      this.config.numHashes,
      16,
      this.config.shingleSize
    );
    const codeAST = new CodeSimilarityStrategy();

    // GitHub: Exact -> Normalized -> SimHash -> AST Structural Clone
    this.registry.registerSourceStrategy('github', simHash);
    this.registry.registerSourceStrategy('github', codeAST);

    // Documentation / DevDocs: Exact -> Normalized -> SimHash
    this.registry.registerSourceStrategy('documentation', simHash);
    this.registry.registerSourceStrategy('devdocs', simHash);
    this.registry.registerSourceStrategy('doc', simHash);

    // Stack Overflow & Reddit: Exact -> Normalized -> MinHash LSH
    this.registry.registerSourceStrategy('stackoverflow', minHash);
    this.registry.registerSourceStrategy('stack', minHash);
    this.registry.registerSourceStrategy('reddit', minHash);

    // Common Crawl: Exact -> Normalized -> MinHash LSH
    this.registry.registerSourceStrategy('commoncrawl', minHash);
    this.registry.registerSourceStrategy('cc', minHash);

    // Wikipedia: Exact -> Normalized -> SimHash
    this.registry.registerSourceStrategy('wikipedia', simHash);
    this.registry.registerSourceStrategy('wiki', simHash);
    this.registry.registerSourceStrategy('wikipedia_dump', simHash);

    // Books & Competitive Programming: Protected (Exact & Normalized only)
  }

  /**
   * Runs multi-stage deduplication over corpusInputPath.
   *
   * @param corpusInputPath Input corpus JSONL path (default 'output/corpus/corpus.jsonl')
   * @param outputPath Output deduplicated JSONL path (default 'output/deduplicated/deduplicated.jsonl')
   * @param reportPath Audit report JSON path (default 'output/deduplicated/duplicates_removed.json')
   * @param onProgress Logging callback
   * @returns DedupReport object
   */
  public async runDeduplication(
    corpusInputPath = this.config.corpusInputPath,
    outputPath = this.config.deduplicatedOutputPath,
    reportPath = this.config.reportOutputPath,
    onProgress?: DedupProgressCallback
  ): Promise<DedupReport> {
    const startTime = Date.now();
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`Starting Deduplication Engine...`);
    log(`Input Corpus: "${corpusInputPath}"`);

    const auditLogPath = path.join(path.dirname(outputPath), 'duplicates_removed_log.jsonl');
    await this.writer.initPerSourceDirectory(path.dirname(outputPath), corpusInputPath);
    await this.writer.initAuditLog(auditLogPath);

    let documentsProcessed = 0;
    let exactDuplicates = 0;
    let nearDuplicates = 0;
    let uniqueDocuments = 0;
    let totalTokensProcessed = 0;
    let totalTokensAccepted = 0;
    let totalTokensRejected = 0;
    const perStrategyBreakdown: Record<string, number> = {};
    const perSourceBreakdown: Record<string, { total: number; accepted: number; rejected: number; totalTokens: number; acceptedTokens: number; rejectedTokens: number }> = {};
    let buffer: any[] = [];
    let auditBuffer: any[] = [];
    const batchSize = this.config.batchSize || 1000;

    let totalEstimatedDocuments = 0;
    try {
      const valReportPath = 'output/validated/validation-report.json';
      const valReportRaw = await fs.promises.readFile(valReportPath, 'utf-8');
      const valData = JSON.parse(valReportRaw);
      totalEstimatedDocuments = valData.acceptedDocuments || valData.totalDocuments || 0;
      if (!totalEstimatedDocuments) {
        const statsPath = 'output/corpus/statistics.json';
        const statsRaw = await fs.promises.readFile(statsPath, 'utf-8');
        const reportData = JSON.parse(statsRaw);
        totalEstimatedDocuments = reportData.totalEvaluated;
      }
    } catch {
      // Non-blocking fallback
    }

    log(`Scanning and streaming candidate documents from "${corpusInputPath}"...`);

    for await (const doc of this.pipeline.stream(corpusInputPath)) {
      documentsProcessed++;
      const source = (doc.source || doc.plugin || 'unknown').toLowerCase();
      const docAny = doc as any;
      const docTokens = Number(docAny.estimatedTokens || docAny.metadata?.estimatedTokens || Math.ceil(((doc.text?.length || 0) + (docAny.fullText?.length || 0)) / 4)) || 0;
      totalTokensProcessed += docTokens;

      if (!perSourceBreakdown[source]) {
        perSourceBreakdown[source] = {
          total: 0,
          accepted: 0,
          rejected: 0,
          totalTokens: 0,
          acceptedTokens: 0,
          rejectedTokens: 0,
        };
      }
      perSourceBreakdown[source].total++;
      perSourceBreakdown[source].totalTokens += docTokens;

      const result = this.engine.processDocument(doc);

      if (result.accepted) {
        uniqueDocuments++;
        totalTokensAccepted += docTokens;
        perSourceBreakdown[source].accepted++;
        perSourceBreakdown[source].acceptedTokens += docTokens;
        buffer.push(result.documentToKeep);

        if (buffer.length >= batchSize) {
          await this.writer.writePerSourceDocuments(buffer, path.dirname(outputPath));
          buffer = [];
        }
      } else {
        totalTokensRejected += docTokens;
        perSourceBreakdown[source].rejected++;
        perSourceBreakdown[source].rejectedTokens += docTokens;
        const stratName = result.checkResult.strategyName || 'UnknownStrategy';
        perStrategyBreakdown[stratName] = (perStrategyBreakdown[stratName] || 0) + 1;

        if (stratName === 'ExactHashStrategy' || stratName === 'NormalizedHashStrategy') {
          exactDuplicates++;
        } else {
          nearDuplicates++;
        }

        auditBuffer.push({
          documentId: doc.id,
          canonicalDocumentId: result.checkResult.duplicateOfId || 'unknown',
          source,
          strategy: stratName,
          similarityScore: result.checkResult.similarityScore ?? 1.0,
          action: 'excluded',
        });

        if (auditBuffer.length >= batchSize) {
          await this.writer.writeAuditRecords(auditBuffer, auditLogPath);
          auditBuffer = [];
        }
      }

      if (documentsProcessed === 1 || documentsProcessed % 1000 === 0) {
        if (totalEstimatedDocuments && totalEstimatedDocuments > 0) {
          const pct = ((documentsProcessed / totalEstimatedDocuments) * 100).toFixed(1);
          log(`  [Deduplication Streaming] ${documentsProcessed.toLocaleString()} / ${totalEstimatedDocuments.toLocaleString()} (${pct}%) docs... (${uniqueDocuments.toLocaleString()} unique, ${(exactDuplicates + nearDuplicates).toLocaleString()} duplicates removed)`);
        } else {
          log(`  [Deduplication Streaming] ${documentsProcessed.toLocaleString()} docs... (${uniqueDocuments.toLocaleString()} unique, ${(exactDuplicates + nearDuplicates).toLocaleString()} duplicates removed)`);
        }
      }
    }

    // Flush remaining buffers
    if (buffer.length > 0) {
      await this.writer.writePerSourceDocuments(buffer, path.dirname(outputPath));
      buffer = [];
    }

    if (auditBuffer.length > 0) {
      await this.writer.writeAuditRecords(auditBuffer, auditLogPath);
      auditBuffer = [];
    }

    const durationMs = Date.now() - startTime;
    const removalPercentage =
      documentsProcessed > 0
        ? Math.round(((exactDuplicates + nearDuplicates) / documentsProcessed) * 10000) / 100
        : 0;

    const report: DedupReport = {
      documentsProcessed,
      exactDuplicates,
      nearDuplicates,
      uniqueDocuments,
      totalTokensProcessed,
      totalTokensAccepted,
      totalTokensRejected,
      removalPercentage,
      perStrategyBreakdown,
      perSourceBreakdown,
      durationMs,
    };

    await this.writer.writeReport(report, reportPath);

    log(`\n======================================================`);
    log(`             📊 DEDUPLICATION SUMMARY REPORT          `);
    log(`======================================================`);
    log(`  Total Documents Processed : ${documentsProcessed.toLocaleString()} (~${(totalTokensProcessed / 1_000_000_000).toFixed(2)}B tokens)`);
    log(`  Exact Duplicates Removed  : ${exactDuplicates.toLocaleString()}`);
    log(`  Near Duplicates Removed   : ${nearDuplicates.toLocaleString()}`);
    log(`  Retained Unique Documents : ${uniqueDocuments.toLocaleString()} (~${(totalTokensAccepted / 1_000_000_000).toFixed(2)}B tokens)`);
    log(`  Duplicate Token Savings   : ~${(totalTokensRejected / 1_000_000).toFixed(1)}M tokens removed`);
    log(`  Overall Removal Rate      : ${removalPercentage}%`);
    log(`------------------------------------------------------`);
    log(`  📌 Per-Source Acceptance & Token Breakdown:`);
    for (const [src, stats] of Object.entries(perSourceBreakdown)) {
      const rate = stats.total > 0 ? ((stats.accepted / stats.total) * 100).toFixed(1) : '100.0';
      const keptTok = (stats.acceptedTokens / 1_000_000).toFixed(1);
      const rejTok = (stats.rejectedTokens / 1_000_000).toFixed(1);
      log(`    • ${src.padEnd(16)}: ${stats.accepted.toLocaleString()} kept (~${keptTok}M tokens) / ${stats.rejected.toLocaleString()} rejected (~${rejTok}M tokens) [${rate}% kept]`);
    }
    log(`======================================================`);
    log(`  Clean Corpus Saved To: "${path.dirname(outputPath)}"`);
    log(`  Audit Report Saved To: "${reportPath}"`);
    log(`  Audit Log Saved To   : "${auditLogPath}"\n`);

    return report;
  }
}
