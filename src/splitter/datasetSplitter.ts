import fs from 'node:fs/promises';
import { createReadStream, createWriteStream, existsSync, WriteStream } from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { SplitterConfig, SplitterConfigInput } from './config/splitterConfig.js';
import { SplitterConfigLoader } from './config/splitterConfigLoader.js';
import { deterministicShuffle } from './prng/mulberry32.js';
import {
  SplitManifest,
  SplitManifestSchema,
  SplitRatios,
  SplitReport,
  SplitReportSchema,
  SplitSourceStats,
} from './types/index.js';
import { CorpusDocument } from '../corpus/types/index.js';
import { GroupExtractor } from './grouping/groupExtractor.js';
import {
  GroupWeightEntry,
  WeightedGroupAllocator,
} from './allocator/weightedGroupAllocator.js';
import { GroupLeakageAuditor } from './auditor/groupLeakageAuditor.js';

export type SplitterProgressCallback = (message: string) => void;

/**
 * Master DatasetSplitter Subsystem:
 * Performs group-aware, leakage-safe stratified dataset splitting across all 9 corpus domains.
 * Uses a Global Weighted Multi-Way Allocator (LPT + Candidate-Restricted 2-Opt) to partition
 * indivisible entities (repositories, books, threads, documentation families, URL entities)
 * into TRAIN, VALIDATION, and TEST partitions.
 */
export class DatasetSplitter {
  private readonly configLoader: SplitterConfigLoader;

  constructor(private readonly customConfigLoader?: SplitterConfigLoader) {
    this.configLoader = customConfigLoader || new SplitterConfigLoader();
  }

  public shuffle<T extends ArrayLike<number> | any[]>(indices: T, seed = 42): T {
    return deterministicShuffle(indices, seed);
  }

  public split(
    totalCount: number,
    ratios: SplitRatios = { train: 0.90, validation: 0.05, test: 0.05 }
  ): { trainCount: number; validationCount: number; testCount: number } {
    const trainCount = Math.floor(totalCount * ratios.train);
    const validationCount = Math.floor(totalCount * ratios.validation);
    const testCount = totalCount - trainCount - validationCount;
    return { trainCount, validationCount, testCount };
  }

  public async writeJSONL(docs: CorpusDocument[], targetPath: string): Promise<void> {
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    const lines = docs.map((d) => JSON.stringify(d)).join('\n') + (docs.length > 0 ? '\n' : '');
    await fs.writeFile(targetPath, lines, 'utf-8');
  }

  public async writeTXT(docs: CorpusDocument[], targetPath: string): Promise<void> {
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    const textBlocks = docs.map((d) => `<|startofdoc|>\n${d.text || ''}\n<|endofdoc|>\n\n`).join('');
    await fs.writeFile(targetPath, textBlocks, 'utf-8');
  }

  private getDocTokens(doc: CorpusDocument): number {
    if (typeof doc.metadata?.estimatedTokens === 'number' && doc.metadata.estimatedTokens > 0) {
      return doc.metadata.estimatedTokens;
    }
    const textLen = (doc.text || '').length;
    return Math.max(1, Math.round(textLen / 4.0));
  }

  public async generateManifest(
    manifest: SplitManifest,
    targetPath = 'output/split_clean/split_manifest.json'
  ): Promise<string> {
    const validated = SplitManifestSchema.parse(manifest);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  public async generateReport(
    report: SplitReport,
    targetPath = 'output/split_clean/split_report.json'
  ): Promise<string> {
    const validated = SplitReportSchema.parse(report);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  /**
   * Runs group-aware stratified dataset splitting across all input files.
   */
  public async splitCorpus(
    inputConfig?: SplitterConfigInput,
    onProgress?: SplitterProgressCallback
  ): Promise<{ manifest: SplitManifest; report: SplitReport }> {
    const startTime = Date.now();
    const config = this.configLoader.load(inputConfig, 'config/json/splitter.json');

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`================================================================`);
    log(`   🛡️ GROUP-AWARE STRATIFIED DATASET SPLITTER ENGINE (V2)      `);
    log(`================================================================`);
    log(`Input Directory     : "${config.inputDir || config.inputPath}"`);
    log(`Output Directory    : "${config.outputDir}"`);
    log(`Target Split Ratios : Train ${(config.trainRatio * 100).toFixed(2)}%, Val ${(config.validationRatio * 100).toFixed(2)}%, Test ${(config.testRatio * 100).toFixed(2)}%`);
    log(`Group-Aware Mode    : ${config.groupingEnabled ? 'ENABLED (Zero Cross-Split Group Leakage)' : 'DISABLED'}`);
    log(`Allocation Objective: ${config.allocationObjective}`);
    log(`Random Seed         : ${config.seed}`);
    log(`2-Opt Max Candidates: ${config.maxSwapCandidates} (Max Iterations: ${config.maxRefinementIterations})`);
    log(`================================================================\n`);

    const trainDir = path.join(config.outputDir, 'train');
    const valDir = path.join(config.outputDir, 'validation');
    const testDir = path.join(config.outputDir, 'test');
    const jsonlTrainDir = path.join(config.outputDir, 'jsonl');
    const txtTrainDir = path.join(config.outputDir, 'txt');

    await fs.mkdir(trainDir, { recursive: true });
    await fs.mkdir(valDir, { recursive: true });
    await fs.mkdir(testDir, { recursive: true });

    let candidateFiles: string[] = [];
    let isSingleFileInput = false;

    if (config.inputPath && existsSync(config.inputPath)) {
      candidateFiles = [config.inputPath];
      isSingleFileInput = true;
    } else if (config.inputDir && existsSync(config.inputDir)) {
      const all = await fs.readdir(config.inputDir);
      candidateFiles = all.filter((f) => f.endsWith('.jsonl')).map((f) => path.join(config.inputDir!, f));
    } else if (existsSync('output/selected')) {
      const all = await fs.readdir('output/selected');
      candidateFiles = all.filter((f) => f.endsWith('.jsonl')).map((f) => path.join('output/selected', f));
    }

    if (isSingleFileInput) {
      await fs.mkdir(jsonlTrainDir, { recursive: true });
      await fs.mkdir(txtTrainDir, { recursive: true });
    }

    let globalCandidateDocs = 0;
    let globalCandidateTokens = 0;
    let globalTrainDocs = 0;
    let globalTrainTokens = 0;
    let globalValDocs = 0;
    let globalValTokens = 0;
    let globalTestDocs = 0;
    let globalTestTokens = 0;
    let globalUniqueGroups = 0;

    const sourceStatsMap: Record<string, SplitSourceStats> = {};
    const generatedFiles: string[] = [];

    // Optional legacy streams for single-file input mode
    const legacyTrainJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'train.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyValJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'validation.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyTestJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'test.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;

    const legacyTrainTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'train.txt'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyValTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'validation.txt'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyTestTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'test.txt'), { flags: 'w', encoding: 'utf-8' }) : null;

    const allocator = new WeightedGroupAllocator({
      objective: config.allocationObjective,
      seed: config.seed,
      maxSwapCandidates: config.maxSwapCandidates,
      maxRefinementIterations: config.maxRefinementIterations,
    });

    for (const filePath of candidateFiles) {
      const filename = path.basename(filePath);
      const sourceName = filename.replace(/\.jsonl$/i, '').toLowerCase();

      log(`▶ Processing Source: "${sourceName}" ("${filename}")...`);

      // ─── PASS 1: Group Extraction & Weight Accumulation ────────────
      const groupWeightsMap = new Map<string, { tokenWeight: number; docCount: number }>();
      let sourceCandidateDocs = 0;
      let sourceCandidateTokens = 0;
      let detectedEntityType = 'document';

      const pass1Stream = createReadStream(filePath, { encoding: 'utf-8' });
      const pass1Rl = readline.createInterface({ input: pass1Stream, crlfDelay: Infinity });

      for await (const line of pass1Rl) {
        const trimmed = line.trim();
        if (!trimmed) continue;

        sourceCandidateDocs++;
        let tokens = 0;
        let groupKey = '';

        try {
          const doc: CorpusDocument = JSON.parse(trimmed);
          tokens = this.getDocTokens(doc);
          if (config.groupingEnabled) {
            const extractRes = GroupExtractor.extractGroup(doc, sourceName);
            groupKey = extractRes.groupKey;
            detectedEntityType = extractRes.entityType;
          } else {
            groupKey = `doc:${doc.id || sourceCandidateDocs}`;
          }
        } catch {
          tokens = Math.max(1, Math.round(trimmed.length / 4.0));
          groupKey = `raw_doc:${sourceCandidateDocs}`;
        }

        sourceCandidateTokens += tokens;

        const existing = groupWeightsMap.get(groupKey);
        if (existing) {
          existing.tokenWeight += tokens;
          existing.docCount += 1;
        } else {
          groupWeightsMap.set(groupKey, { tokenWeight: tokens, docCount: 1 });
        }
      }

      const groupEntries: GroupWeightEntry[] = Array.from(groupWeightsMap.entries()).map(
        ([groupKey, data]) => ({
          groupKey,
          tokenWeight: data.tokenWeight,
          docCount: data.docCount,
        })
      );

      // ─── ALLOCATION: Global Weighted Group Partitioning ────────────
      const allocResult = allocator.allocate(groupEntries, {
        train: config.trainRatio,
        validation: config.validationRatio,
        test: config.testRatio,
      });

      log(
        `  • Unique Groups : ${allocResult.totalGroups.toLocaleString()} (${detectedEntityType})\n` +
        `  • Total Tokens  : ${allocResult.totalTokens.toLocaleString()}\n` +
        `  • Achieved Pct  : Train ${(allocResult.achievedRatios.train * 100).toFixed(4)}% | Val ${(allocResult.achievedRatios.validation * 100).toFixed(4)}% | Test ${(allocResult.achievedRatios.test * 100).toFixed(4)}%\n` +
        `  • Ratio Deltas  : Train ${allocResult.ratioDeltas.train > 0 ? '+' : ''}${(allocResult.ratioDeltas.train * 100).toFixed(4)}% | Val ${allocResult.ratioDeltas.validation > 0 ? '+' : ''}${(allocResult.ratioDeltas.validation * 100).toFixed(4)}% | Test ${allocResult.ratioDeltas.test > 0 ? '+' : ''}${(allocResult.ratioDeltas.test * 100).toFixed(4)}%\n` +
        `  • 2-Opt Refine  : ${allocResult.refinementIterationsPerformed} iterations (${allocResult.swapsExecuted} swaps)`
      );

      // ─── PASS 2: Streaming Partition Dispatch ──────────────────────
      const outTrainPath = path.join(trainDir, filename);
      const outValPath = path.join(valDir, filename);
      const outTestPath = path.join(testDir, filename);

      const trainStream = createWriteStream(outTrainPath, { flags: 'w', encoding: 'utf-8' });
      const valStream = createWriteStream(outValPath, { flags: 'w', encoding: 'utf-8' });
      const testStream = createWriteStream(outTestPath, { flags: 'w', encoding: 'utf-8' });

      generatedFiles.push(outTrainPath, outValPath, outTestPath);

      let srcTrainDocs = 0;
      let srcTrainTokens = 0;
      let srcValDocs = 0;
      let srcValTokens = 0;
      let srcTestDocs = 0;
      let srcTestTokens = 0;

      const writeBatch = async (stream: WriteStream | null, batch: string[]) => {
        if (!stream || batch.length === 0) return;
        for (let i = 0; i < batch.length; i++) {
          if (!stream.write(batch[i] + '\n')) {
            await new Promise<void>((resolve) => stream.once('drain', resolve));
          }
        }
      };

      let trainBatch: string[] = [];
      let valBatch: string[] = [];
      let testBatch: string[] = [];
      let legacyTrainBatch: string[] = [];
      let legacyValBatch: string[] = [];
      let legacyTestBatch: string[] = [];
      let legacyTrainTxtBatch: string[] = [];
      let legacyValTxtBatch: string[] = [];
      let legacyTestTxtBatch: string[] = [];

      const pass2Stream = createReadStream(filePath, { encoding: 'utf-8' });
      const pass2Rl = readline.createInterface({ input: pass2Stream, crlfDelay: Infinity });
      let lineDocIdx = 0;

      for await (const line of pass2Rl) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        lineDocIdx++;

        let tokens = 0;
        let textContent = '';
        let groupKey = '';

        try {
          const doc: CorpusDocument = JSON.parse(trimmed);
          tokens = this.getDocTokens(doc);
          textContent = doc.text || '';
          if (config.groupingEnabled) {
            groupKey = GroupExtractor.extractGroup(doc, sourceName).groupKey;
          } else {
            groupKey = `doc:${doc.id || lineDocIdx}`;
          }
        } catch {
          tokens = Math.max(1, Math.round(trimmed.length / 4.0));
          textContent = trimmed;
          groupKey = `raw_doc:${lineDocIdx}`;
        }

        const txtBlock = `<|startofdoc|>\n${textContent}\n<|endofdoc|>\n`;
        const assignment = allocResult.groupAssignments.get(groupKey) ?? 0;

        if (assignment === 0) {
          trainBatch.push(trimmed);
          legacyTrainBatch.push(trimmed);
          legacyTrainTxtBatch.push(txtBlock);
          srcTrainDocs++;
          srcTrainTokens += tokens;

          if (trainBatch.length >= 2000) {
            await writeBatch(trainStream, trainBatch);
            await writeBatch(legacyTrainJsonl, legacyTrainBatch);
            await writeBatch(legacyTrainTxt, legacyTrainTxtBatch);
            trainBatch = [];
            legacyTrainBatch = [];
            legacyTrainTxtBatch = [];
          }
        } else if (assignment === 1) {
          valBatch.push(trimmed);
          legacyValBatch.push(trimmed);
          legacyValTxtBatch.push(txtBlock);
          srcValDocs++;
          srcValTokens += tokens;

          if (valBatch.length >= 2000) {
            await writeBatch(valStream, valBatch);
            await writeBatch(legacyValJsonl, legacyValBatch);
            await writeBatch(legacyValTxt, legacyValTxtBatch);
            valBatch = [];
            legacyValBatch = [];
            legacyValTxtBatch = [];
          }
        } else {
          testBatch.push(trimmed);
          legacyTestBatch.push(trimmed);
          legacyTestTxtBatch.push(txtBlock);
          srcTestDocs++;
          srcTestTokens += tokens;

          if (testBatch.length >= 2000) {
            await writeBatch(testStream, testBatch);
            await writeBatch(legacyTestJsonl, legacyTestBatch);
            await writeBatch(legacyTestTxt, legacyTestTxtBatch);
            testBatch = [];
            legacyTestBatch = [];
            legacyTestTxtBatch = [];
          }
        }
      }

      // Flush remaining buffers
      await writeBatch(trainStream, trainBatch);
      await writeBatch(valStream, valBatch);
      await writeBatch(testStream, testBatch);
      await writeBatch(legacyTrainJsonl, legacyTrainBatch);
      await writeBatch(legacyValJsonl, legacyValBatch);
      await writeBatch(legacyTestJsonl, legacyTestBatch);
      await writeBatch(legacyTrainTxt, legacyTrainTxtBatch);
      await writeBatch(legacyValTxt, legacyValTxtBatch);
      await writeBatch(legacyTestTxt, legacyTestTxtBatch);

      await new Promise((resolve) => trainStream.end(resolve));
      await new Promise((resolve) => valStream.end(resolve));
      await new Promise((resolve) => testStream.end(resolve));

      sourceStatsMap[sourceName] = {
        source: sourceName,
        entityType: detectedEntityType,
        uniqueGroupsCount: allocResult.totalGroups,
        candidateDocuments: sourceCandidateDocs,
        candidateTokens: sourceCandidateTokens,
        trainDocuments: srcTrainDocs,
        trainTokens: srcTrainTokens,
        trainGroups: allocResult.achievedGroupCounts.train,
        validationDocuments: srcValDocs,
        validationTokens: srcValTokens,
        valGroups: allocResult.achievedGroupCounts.validation,
        testDocuments: srcTestDocs,
        testTokens: srcTestTokens,
        testGroups: allocResult.achievedGroupCounts.test,
        achievedRatios: allocResult.achievedRatios,
        ratioDeltas: allocResult.ratioDeltas,
      };

      globalCandidateDocs += sourceCandidateDocs;
      globalCandidateTokens += sourceCandidateTokens;
      globalTrainDocs += srcTrainDocs;
      globalTrainTokens += srcTrainTokens;
      globalValDocs += srcValDocs;
      globalValTokens += srcValTokens;
      globalTestDocs += srcTestDocs;
      globalTestTokens += srcTestTokens;
      globalUniqueGroups += allocResult.totalGroups;
    }

    if (isSingleFileInput) {
      if (legacyTrainJsonl) await new Promise((res) => legacyTrainJsonl.end(res));
      if (legacyValJsonl) await new Promise((res) => legacyValJsonl.end(res));
      if (legacyTestJsonl) await new Promise((res) => legacyTestJsonl.end(res));
      if (legacyTrainTxt) await new Promise((res) => legacyTrainTxt.end(res));
      if (legacyValTxt) await new Promise((res) => legacyValTxt.end(res));
      if (legacyTestTxt) await new Promise((res) => legacyTestTxt.end(res));
    }

    const elapsedTimeMs = Date.now() - startTime;
    const globalAchievedRatios = {
      train: globalCandidateTokens > 0 ? Number((globalTrainTokens / globalCandidateTokens).toFixed(6)) : 0,
      validation: globalCandidateTokens > 0 ? Number((globalValTokens / globalCandidateTokens).toFixed(6)) : 0,
      test: globalCandidateTokens > 0 ? Number((globalTestTokens / globalCandidateTokens).toFixed(6)) : 0,
    };
    const globalRatioDeltas = {
      train: Number((globalAchievedRatios.train - config.trainRatio).toFixed(6)),
      validation: Number((globalAchievedRatios.validation - config.validationRatio).toFixed(6)),
      test: Number((globalAchievedRatios.test - config.testRatio).toFixed(6)),
    };

    const manifest: SplitManifest = {
      corpusVersion: '2.0.0',
      corpusHash: '',
      splitRatios: {
        train: config.trainRatio,
        validation: config.validationRatio,
        test: config.testRatio,
      },
      achievedRatios: globalAchievedRatios,
      ratioDeltas: globalRatioDeltas,
      allocationStrategy: 'global_weighted_group_allocator',
      allocationObjective: config.allocationObjective,
      groupingEnabled: config.groupingEnabled,
      randomSeed: config.seed,
      timestamp: new Date().toISOString(),
      totalDocumentCount: globalCandidateDocs,
      totalUniqueGroups: globalUniqueGroups,
      trainCount: globalTrainDocs,
      validationCount: globalValDocs,
      testCount: globalTestDocs,
      totalTokens: globalCandidateTokens,
      trainTokens: globalTrainTokens,
      validationTokens: globalValTokens,
      testTokens: globalTestTokens,
      sources: sourceStatsMap,
      generatedFiles,
    };

    const report: SplitReport = {
      documentsProcessed: globalCandidateDocs,
      totalTokensProcessed: globalCandidateTokens,
      totalGroupsProcessed: globalUniqueGroups,
      trainDocuments: globalTrainDocs,
      validationDocuments: globalValDocs,
      testDocuments: globalTestDocs,
      achievedRatios: globalAchievedRatios,
      sources: sourceStatsMap,
      elapsedTimeMs,
      warnings: [],
      errors: [],
    };

    const manifestPath = config.manifestOutputPath || path.join(config.outputDir, 'split_manifest.json');
    const reportPath = path.join(config.outputDir, 'split_report.json');

    await this.generateManifest(manifest, manifestPath);
    await this.generateReport(report, reportPath);

    // ─── POST-SPLIT FORMAL AUDIT ─────────────────────────────────────
    log(`\n🔍 Running Formal Group-Leakage Verification Audit on "${config.outputDir}"...`);
    const auditReport = await GroupLeakageAuditor.audit(config.outputDir);

    log(
      `================================================================\n` +
      `  📊 DATASET SPLITTER COMPLETE (Verdict: ${auditReport.verdict})\n` +
      `================================================================\n` +
      `  • Total Documents   : ${globalCandidateDocs.toLocaleString()}\n` +
      `  • Total Groups      : ${globalUniqueGroups.toLocaleString()}\n` +
      `  • Total Tokens      : ${globalCandidateTokens.toLocaleString()}\n` +
      `  • Achieved Split    : Train ${(globalAchievedRatios.train * 100).toFixed(4)}% | Val ${(globalAchievedRatios.validation * 100).toFixed(4)}% | Test ${(globalAchievedRatios.test * 100).toFixed(4)}%\n` +
      `  • Leakage Crossings : ${auditReport.summary.totalLeakageViolations} violations (0 allowed)\n` +
      `  • Audit Report      : "${path.join(config.outputDir, 'group_leakage_audit.json')}"\n` +
      `  • Manifest          : "${manifestPath}"\n` +
      `  • Time Elapsed      : ${(elapsedTimeMs / 1000).toFixed(2)}s\n` +
      `================================================================\n`
    );

    return { manifest, report };
  }
}
