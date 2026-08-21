import { fork, ChildProcess } from 'node:child_process';
import fs from 'node:fs/promises';
import { createReadStream, existsSync, statSync } from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { DedupConfig, DedupConfigInput } from './config/dedupConfig.js';
import { DedupConfigLoader } from './config/dedupConfigLoader.js';
import { DedupReport, DuplicateAuditRecord } from './types/index.js';
import { DedupReader } from './storage/dedupReader.js';
import { DedupWriter } from './storage/dedupWriter.js';
import { DocumentFingerprint } from './workers/dedupWorker.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export type DedupProgressCallback = (message: string) => void;

/**
 * ParallelDedupOrchestrator:
 * Dynamic Work-Stealing Multi-Core Parallel Map-Reduce Deduplication Engine.
 * Features central task queueing so workers never sit idle, and full --resume support.
 */
export class ParallelDedupOrchestrator {
  private readonly config: DedupConfig;
  private readonly reader: DedupReader;
  private readonly writer: DedupWriter;

  constructor(inputConfig?: DedupConfigInput) {
    const configLoader = new DedupConfigLoader();
    this.config = configLoader.load(inputConfig);
    this.reader = new DedupReader();
    this.writer = new DedupWriter();
  }

  /**
   * Loads duplicate IDs directly from an existing audit log file.
   */
  private async loadDuplicateIdsFromAuditLog(auditLogPath: string, log: DedupProgressCallback): Promise<Set<string>> {
    const duplicateIds = new Set<string>();
    const start = Date.now();
    const fileStream = createReadStream(auditLogPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({
      input: fileStream,
      crlfDelay: Infinity,
    });

    for await (const line of rl) {
      if (!line.trim()) continue;
      try {
        const record = JSON.parse(line);
        const id = record.documentId || record.duplicateId || record.duplicateDocId || record.id || record.docId;
        if (id) {
          duplicateIds.add(id);
        }
      } catch {
        // Skip malformed lines
      }
    }

    const elapsed = ((Date.now() - start) / 1000).toFixed(1);
    log(`  ✅ [RESUME] Loaded ${duplicateIds.size.toLocaleString()} duplicate IDs from audit log in ${elapsed}s.`);
    return duplicateIds;
  }

  /**
   * Discovers all JSONL input files in a file or directory.
   */
  private async discoverJsonlFiles(inputPath: string): Promise<string[]> {
    const stat = await fs.stat(inputPath);
    if (!stat.isDirectory()) {
      return [inputPath];
    }

    const files: string[] = [];
    const scan = async (dir: string) => {
      const entries = await fs.readdir(dir, { withFileTypes: true });
      for (const entry of entries) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          if (!entry.name.includes('.ipynb_checkpoints')) {
            await scan(full);
          }
        } else if (entry.isFile() && entry.name.endsWith('.jsonl') && !entry.name.includes('-checkpoint')) {
          files.push(full);
        }
      }
    };

    await scan(inputPath);
    return files.sort();
  }

  /**
   * Executes dynamic work-stealing multi-threaded two-pass deduplication.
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

    const numCores = Math.max(1, os.cpus().length);
    log(`======================================================`);
    log(`  ⚡ DYNAMIC WORK-STEALING PARALLEL DEDUP ENGINE     `);
    log(`======================================================`);
    log(`Input Corpus : "${corpusInputPath}"`);
    log(`Output Dir   : "${path.dirname(outputPath)}"`);
    log(`CPU Cores    : ${numCores} available`);

    const inputFiles = await this.discoverJsonlFiles(corpusInputPath);
    log(`Discovered ${inputFiles.length} candidate JSONL files to process.`);

    if (inputFiles.length === 0) {
      log(`⚠️ No input files found. Exiting.`);
      return {
        documentsProcessed: 0,
        exactDuplicates: 0,
        nearDuplicates: 0,
        uniqueDocuments: 0,
        totalTokensProcessed: 0,
        totalTokensAccepted: 0,
        totalTokensRejected: 0,
        removalPercentage: 0,
        perStrategyBreakdown: {},
        durationMs: 0,
      };
    }

    const workerCount = Math.min(numCores, inputFiles.length, 32);
    const auditLogPath = path.resolve(path.dirname(outputPath), 'duplicates_removed_log.jsonl');

    let hasValidAuditLog = false;
    try {
      if (existsSync(auditLogPath)) {
        const stats = statSync(auditLogPath);
        if (stats.size > 0) {
          hasValidAuditLog = true;
        }
      }
    } catch {
      hasValidAuditLog = false;
    }

    const isResumeRequested = process.argv.includes('--resume') || !!(this.config as any).resume;
    const canResume = isResumeRequested && hasValidAuditLog;

    await this.writer.initPerSourceDirectory(path.dirname(outputPath), corpusInputPath);

    const isTs = __filename.endsWith('.ts');
    const workerScriptPath = path.resolve(__dirname, isTs ? 'workers/dedupWorker.ts' : 'workers/dedupWorker.js');

    let duplicateIds = new Set<string>();
    let totalDocsEvaluated = 0;
    let exactDuplicates = 0;
    let nearDuplicates = 0;
    let peakDocsPerSec = 0;
    let tailStartTimestamp = 0;
    let tailStartDocs = 0;
    const perStrategyBreakdown: Record<string, number> = {};

    if (canResume) {
      log(`\n🔄 [RESUME MODE] Found existing duplicate audit log at "${auditLogPath}".`);
      log(`⏩ Skipping Pass 1 (Fingerprinting & Indexing)...`);
      duplicateIds = await this.loadDuplicateIdsFromAuditLog(auditLogPath, log);
      exactDuplicates = duplicateIds.size;
    } else {
      if (isResumeRequested && !hasValidAuditLog) {
        log(`\n⚠️ [--resume specified] Audit log "${auditLogPath}" not found or empty. Running full Pass 1.`);
      }
      await this.writer.initAuditLog(auditLogPath);
      // ==========================================
      // PASS 1: DYNAMIC WORK-STEALING FINGERPRINTING
      // ==========================================
      log(`\n🚀 [PASS 1/2] Parallel Fingerprinting across ${workerCount} dynamic workers...`);

      const globalExactHashes = new Map<string, { id: string; score: number }>();
      const globalNormalizedHashes = new Map<string, { id: string; score: number }>();
      const sourceSimHashes = new Map<string, Map<string, { id: string; score: number }>>();
      const sourceAstHashes = new Map<string, Map<string, { id: string; score: number }>>();

      const auditRecords: DuplicateAuditRecord[] = [];
      let lastLogDocCount = 0;
      let filesProcessedPass1 = 0;

      const processFingerprints = (fingerprints: DocumentFingerprint[]) => {
      for (const fp of fingerprints) {
        totalDocsEvaluated++;

        // 1. Tier 1: Global Exact Hash
        const exactMatch = globalExactHashes.get(fp.exactHash);
        if (exactMatch) {
          duplicateIds.add(fp.id);
          exactDuplicates++;
          perStrategyBreakdown['ExactHashStrategy'] = (perStrategyBreakdown['ExactHashStrategy'] || 0) + 1;
          auditRecords.push({
            documentId: fp.id,
            canonicalDocumentId: exactMatch.id,
            source: fp.source,
            strategy: 'ExactHashStrategy',
            similarityScore: 1.0,
            action: 'excluded',
          });
          continue;
        }
        globalExactHashes.set(fp.exactHash, { id: fp.id, score: fp.qualityScore });

        // 2. Tier 1: Global Normalized Hash
        const normMatch = globalNormalizedHashes.get(fp.normalizedHash);
        if (normMatch) {
          duplicateIds.add(fp.id);
          exactDuplicates++;
          perStrategyBreakdown['NormalizedHashStrategy'] = (perStrategyBreakdown['NormalizedHashStrategy'] || 0) + 1;
          auditRecords.push({
            documentId: fp.id,
            canonicalDocumentId: normMatch.id,
            source: fp.source,
            strategy: 'NormalizedHashStrategy',
            similarityScore: 1.0,
            action: 'excluded',
          });
          continue;
        }
        globalNormalizedHashes.set(fp.normalizedHash, { id: fp.id, score: fp.qualityScore });

        // 3. Tier 2: Source-specific AST Clones (GitHub)
        if (fp.source === 'github' && fp.astHash) {
          if (!sourceAstHashes.has(fp.source)) {
            sourceAstHashes.set(fp.source, new Map());
          }
          const astMap = sourceAstHashes.get(fp.source)!;
          const astMatch = astMap.get(fp.astHash);
          if (astMatch) {
            duplicateIds.add(fp.id);
            nearDuplicates++;
            perStrategyBreakdown['CodeSimilarityStrategy'] = (perStrategyBreakdown['CodeSimilarityStrategy'] || 0) + 1;
            auditRecords.push({
              documentId: fp.id,
              canonicalDocumentId: astMatch.id,
              source: fp.source,
              strategy: 'CodeSimilarityStrategy',
              similarityScore: 1.0,
              action: 'excluded',
            });
            continue;
          }
          astMap.set(fp.astHash, { id: fp.id, score: fp.qualityScore });
        }

        // 4. Tier 2: Source-specific SimHash / MinHash
        if (fp.simHash && fp.source !== 'books' && fp.source !== 'cp') {
          if (!sourceSimHashes.has(fp.source)) {
            sourceSimHashes.set(fp.source, new Map());
          }
          const simMap = sourceSimHashes.get(fp.source)!;
          const simMatch = simMap.get(fp.simHash);
          if (simMatch) {
            duplicateIds.add(fp.id);
            nearDuplicates++;
            const strat = (fp.source === 'stackoverflow' || fp.source === 'reddit' || fp.source === 'commoncrawl')
              ? 'MinHashLshStrategy'
              : 'SimHashStrategy';
            perStrategyBreakdown[strat] = (perStrategyBreakdown[strat] || 0) + 1;
            auditRecords.push({
              documentId: fp.id,
              canonicalDocumentId: simMatch.id,
              source: fp.source,
              strategy: strat,
              similarityScore: 0.95,
              action: 'excluded',
            });
            continue;
          }
          simMap.set(fp.simHash, { id: fp.id, score: fp.qualityScore });
        }
      }

      if (totalDocsEvaluated - lastLogDocCount >= 10000) {
        lastLogDocCount = totalDocsEvaluated;
        const elapsedSec = Math.max(1, (Date.now() - startTime) / 1000);
        const rate = Math.round(totalDocsEvaluated / elapsedSec);
        if (rate > peakDocsPerSec) peakDocsPerSec = rate;

        const pct = Math.min(100, (totalDocsEvaluated / 5879418) * 100);
        if (pct >= 80 && tailStartTimestamp === 0) {
          tailStartTimestamp = Date.now();
          tailStartDocs = totalDocsEvaluated;
        }

        const barWidth = 20;
        const filled = Math.round((pct / 100) * barWidth);
        const bar = '█'.repeat(filled) + '░'.repeat(Math.max(0, barWidth - filled));
        const remainingDocs = Math.max(0, 5879418 - totalDocsEvaluated);
        const etaSec = rate > 0 ? Math.round(remainingDocs / rate) : 0;
        const mins = Math.floor(etaSec / 60);
        const secs = etaSec % 60;
        const etaStr = mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
        log(`  [Pass 1] [${bar}] ${pct.toFixed(1)}% | ${totalDocsEvaluated.toLocaleString()} / ~5.88M | ${filesProcessedPass1}/${inputFiles.length} files | ${duplicateIds.size.toLocaleString()} dupes | ${rate.toLocaleString()} docs/s | ETA: ${etaStr}`);
      }
    };

    // Shared Dynamic Task Queue
    const pass1FileQueue = [...inputFiles];

    await new Promise<void>((resolve, reject) => {
      let activeWorkers = workerCount;

      for (let i = 0; i < workerCount; i++) {
        const child: ChildProcess = fork(workerScriptPath, [], {
          execArgv: process.execArgv,
        });

        const assignNextFile = () => {
          if (pass1FileQueue.length > 0) {
            const nextFile = pass1FileQueue.shift()!;
            child.send({ mode: 'process_file_pass1', filePath: nextFile });
          } else {
            child.kill();
            activeWorkers--;
            if (activeWorkers === 0) {
              resolve();
            }
          }
        };

        child.on('message', (msg: any) => {
          if (msg.type === 'file_processed_pass1') {
            filesProcessedPass1++;
            processFingerprints(msg.fingerprints);
            assignNextFile();
          } else if (msg.type === 'error') {
            child.kill();
            reject(new Error(msg.error));
          }
        });

        child.on('error', (err) => {
          reject(err);
        });

        child.on('exit', (code) => {
          if (code !== 0 && code !== null && pass1FileQueue.length > 0) {
            reject(new Error(`Worker exited with code ${code} while files remained in queue`));
          }
        });

        // Seed initial file
        assignNextFile();
      }
    });

    const pass1Duration = ((Date.now() - startTime) / 1000).toFixed(1);
    log(`\n✅ [PASS 1 COMPLETE] Processed ${totalDocsEvaluated.toLocaleString()} documents across ${filesProcessedPass1} files in ${pass1Duration}s.`);
    log(`   Identified ${duplicateIds.size.toLocaleString()} duplicates (${exactDuplicates.toLocaleString()} exact, ${nearDuplicates.toLocaleString()} near-duplicates).`);

    // Stream audit log records to disk
    if (auditRecords.length > 0) {
      log(`Writing ${auditRecords.length.toLocaleString()} duplicate audit records to "${auditLogPath}"...`);
      await this.writer.writeAuditRecords(auditRecords, auditLogPath);
    }
  }

    // ==========================================
    // PASS 2: DYNAMIC WORK-STEALING STREAM WRITING
    // ==========================================
    const pass2Start = Date.now();
    log(`\n🚀 [PASS 2/2] Parallel Streaming Unique Documents across ${workerCount} dynamic workers...`);

    const perSourceBreakdown: Record<string, { total: number; accepted: number; rejected: number; totalTokens: number; acceptedTokens: number; rejectedTokens: number }> = {};
    const pass2FileQueue = [...inputFiles];
    let filesProcessedPass2 = 0;

    await new Promise<void>((resolve, reject) => {
      let activeWorkers = workerCount;

      for (let i = 0; i < workerCount; i++) {
        const child: ChildProcess = fork(workerScriptPath, [], {
          execArgv: process.execArgv,
        });

        const assignNextFile = () => {
          if (pass2FileQueue.length > 0) {
            const nextFile = pass2FileQueue.shift()!;
            child.send({
              mode: 'process_file_pass2',
              filePath: nextFile,
            });
          } else {
            child.kill();
            activeWorkers--;
            if (activeWorkers === 0) {
              resolve();
            }
          }
        };

        child.on('message', (msg: any) => {
          if (msg.type === 'pass2_initialized') {
            assignNextFile();
          } else if (msg.type === 'file_processed_pass2') {
            filesProcessedPass2++;
            for (const [src, s] of Object.entries(msg.stats as Record<string, any>)) {
              if (!perSourceBreakdown[src]) {
                perSourceBreakdown[src] = { total: 0, accepted: 0, rejected: 0, totalTokens: 0, acceptedTokens: 0, rejectedTokens: 0 };
              }
              perSourceBreakdown[src].total += s.total;
              perSourceBreakdown[src].accepted += s.accepted;
              perSourceBreakdown[src].rejected += s.rejected;
              perSourceBreakdown[src].totalTokens += s.totalTokens;
              perSourceBreakdown[src].acceptedTokens += s.acceptedTokens;
              perSourceBreakdown[src].rejectedTokens += s.rejectedTokens;
            }

            if (filesProcessedPass2 % 50 === 0 || filesProcessedPass2 === inputFiles.length) {
              const p2Elapsed = Math.max(1, (Date.now() - pass2Start) / 1000);
              const p2Pct = Math.min(100, (filesProcessedPass2 / inputFiles.length) * 100);
              const barWidth = 20;
              const filled = Math.round((p2Pct / 100) * barWidth);
              const bar = '█'.repeat(filled) + '░'.repeat(Math.max(0, barWidth - filled));
              const fileRate = (filesProcessedPass2 / p2Elapsed).toFixed(1);
              log(`  [Pass 2] [${bar}] ${p2Pct.toFixed(1)}% | ${filesProcessedPass2}/${inputFiles.length} files written | ${fileRate} files/s (${p2Elapsed.toFixed(1)}s elapsed)`);
            }
            assignNextFile();
          } else if (msg.type === 'error') {
            child.kill();
            reject(new Error(msg.error));
          }
        });

        child.on('error', (err) => {
          reject(err);
        });

        child.on('exit', (code) => {
          if (code !== 0 && code !== null && pass2FileQueue.length > 0) {
            reject(new Error(`Worker exited with code ${code} while files remained in queue`));
          }
        });

        // Initialize worker with audit log path once
        child.send({
          mode: 'init_pass2',
          auditLogPath,
          outputDir: path.dirname(outputPath),
        });
      }
    });

    const totalDuration = Date.now() - startTime;
    let totalTokensProcessed = 0;
    let totalTokensAccepted = 0;
    let totalTokensRejected = 0;
    let uniqueDocuments = 0;

    for (const stats of Object.values(perSourceBreakdown)) {
      totalTokensProcessed += stats.totalTokens;
      totalTokensAccepted += stats.acceptedTokens;
      totalTokensRejected += stats.rejectedTokens;
      uniqueDocuments += stats.accepted;
    }

    const removalPercentage =
      totalDocsEvaluated > 0
        ? Math.round(((exactDuplicates + nearDuplicates) / totalDocsEvaluated) * 10000) / 100
        : 0;

    const tailDurationSec = tailStartTimestamp > 0 ? Math.max(1, (Date.now() - tailStartTimestamp) / 1000) : 1;
    const tailDocs = Math.max(0, totalDocsEvaluated - tailStartDocs);
    const tailRate = Math.round(tailDocs / tailDurationSec);
    const tailEfficiencyPct = peakDocsPerSec > 0 ? Math.min(100, Math.round((tailRate / peakDocsPerSec) * 100)) : 100;

    const report: DedupReport = {
      documentsProcessed: totalDocsEvaluated,
      exactDuplicates,
      nearDuplicates,
      uniqueDocuments,
      totalTokensProcessed,
      totalTokensAccepted,
      totalTokensRejected,
      removalPercentage,
      perStrategyBreakdown,
      perSourceBreakdown,
      peakThroughputDocsPerSec: peakDocsPerSec,
      tailThroughputDocsPerSec: tailRate,
      tailEfficiencyPercentage: tailEfficiencyPct,
      durationMs: totalDuration,
      generatedAt: new Date().toISOString(),
    };

    await this.writer.writeReport(report, reportPath);

    log(`\n======================================================`);
    log(`             📊 DEDUPLICATION SUMMARY REPORT          `);
    log(`======================================================`);
    log(`  Total Documents Processed : ${totalDocsEvaluated.toLocaleString()} (~${(totalTokensProcessed / 1_000_000_000).toFixed(2)}B tokens)`);
    log(`  Exact Duplicates Removed  : ${exactDuplicates.toLocaleString()}`);
    log(`  Near Duplicates Removed   : ${nearDuplicates.toLocaleString()}`);
    log(`  Retained Unique Documents : ${uniqueDocuments.toLocaleString()} (~${(totalTokensAccepted / 1_000_000_000).toFixed(2)}B tokens)`);
    log(`  Duplicate Token Savings   : ~${(totalTokensRejected / 1_000_000).toFixed(1)}M tokens removed`);
    log(`  Overall Removal Rate      : ${removalPercentage}%`);
    log(`  Total Execution Time      : ${(totalDuration / 1000).toFixed(1)}s (${(totalDuration / 60000).toFixed(1)} min)`);
    
    log(`  Tail Efficiency (80-100%) : ${tailEfficiencyPct}% (${tailRate.toLocaleString()} docs/s tail vs ${peakDocsPerSec.toLocaleString()} docs/s peak)`);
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
