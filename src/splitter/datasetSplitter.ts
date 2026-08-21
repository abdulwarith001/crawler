import fs from 'node:fs/promises';
import { createReadStream, createWriteStream, existsSync, WriteStream } from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { SplitterConfig, SplitterConfigInput } from './config/splitterConfig.js';
import { SplitterConfigLoader } from './config/splitterConfigLoader.js';
import { deterministicShuffle } from './prng/mulberry32.js';
import {
  SplitAssignment,
  SplitManifest,
  SplitManifestSchema,
  SplitRatios,
  SplitReport,
  SplitReportSchema,
  SplitSourceStats,
} from './types/index.js';
import { CorpusDocument, CorpusDocumentSchema } from '../corpus/types/index.js';

export type SplitterProgressCallback = (message: string) => void;

/**
 * Master DatasetSplitter Subsystem & Facade API:
 * Performs stratified per-source splitting, ensures domain balance,
 * creates clean output/split/{train,validation,test}/{source}.jsonl files,
 * and emits split_manifest.json and split_report.json with token accounting.
 */
export class DatasetSplitter {
  private readonly configLoader: SplitterConfigLoader;

  constructor(private readonly customConfigLoader?: SplitterConfigLoader) {
    this.configLoader = customConfigLoader || new SplitterConfigLoader();
  }

  private getDocTokens(doc: CorpusDocument): number {
    if (typeof doc.metadata?.estimatedTokens === 'number' && doc.metadata.estimatedTokens > 0) {
      return doc.metadata.estimatedTokens;
    }
    const textLen = (doc.text || '').length;
    return Math.max(1, Math.round(textLen / 4.0));
  }

  public shuffle<T extends ArrayLike<number> | any[]>(indices: T, seed = 42): T {
    return deterministicShuffle(indices, seed);
  }

  public split(
    totalCount: number,
    ratios: SplitRatios = { train: 0.95, validation: 0.03, test: 0.02 }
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

  public async generateManifest(
    manifest: SplitManifest,
    targetPath = 'output/split/split_manifest.json'
  ): Promise<string> {
    const validated = SplitManifestSchema.parse(manifest);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  public async generateReport(
    report: SplitReport,
    targetPath = 'output/split/split_report.json'
  ): Promise<string> {
    const validated = SplitReportSchema.parse(report);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  /**
   * Runs stratified per-source dataset splitting across all files in inputDir or single inputPath.
   */
  public async splitCorpus(
    inputConfig?: SplitterConfigInput,
    onProgress?: SplitterProgressCallback
  ): Promise<{ manifest: SplitManifest; report: SplitReport }> {
    const startTime = Date.now();
    const config = this.configLoader.load(inputConfig, 'config/splitter.json');

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`======================================================`);
    log(`         🔀 STRATIFIED DATASET SPLITTER ENGINE        `);
    log(`======================================================`);
    log(`Input         : "${config.inputDir || config.inputPath}"`);
    log(`Output Dir    : "${config.outputDir}"`);
    log(`Split Ratios  : Train ${(config.trainRatio * 100).toFixed(1)}%, Val ${(config.validationRatio * 100).toFixed(1)}%, Test ${(config.testRatio * 100).toFixed(1)}%`);
    log(`Random Seed   : ${config.seed} (Shuffle: ${config.shuffle})`);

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

    const sourceStatsMap: Record<string, SplitSourceStats> = {};
    const generatedFiles: string[] = [];

    // Global streams for single-file outputs only
    const legacyTrainJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'train.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyValJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'validation.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyTestJsonl = isSingleFileInput ? createWriteStream(path.join(jsonlTrainDir, 'test.jsonl'), { flags: 'w', encoding: 'utf-8' }) : null;

    const legacyTrainTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'train.txt'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyValTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'validation.txt'), { flags: 'w', encoding: 'utf-8' }) : null;
    const legacyTestTxt = isSingleFileInput ? createWriteStream(path.join(txtTrainDir, 'test.txt'), { flags: 'w', encoding: 'utf-8' }) : null;

    for (const filePath of candidateFiles) {
      const filename = path.basename(filePath);
      const sourceName = filename.replace(/\.jsonl$/i, '').toLowerCase();

      log(`\nSplitting source "${sourceName}" from "${filename}"...`);

      // Pass 1: Quick streaming line count (O(1) memory)
      let totalCount = 0;
      const countStream = createReadStream(filePath, { encoding: 'utf-8' });
      const countRl = readline.createInterface({ input: countStream, crlfDelay: Infinity });
      for await (const line of countRl) {
        if (line.trim()) totalCount++;
      }

      const { trainCount, validationCount, testCount } = this.split(totalCount, {
        train: config.trainRatio,
        validation: config.validationRatio,
        test: config.testRatio,
      });

      const indices = new Uint32Array(totalCount);
      for (let i = 0; i < totalCount; i++) indices[i] = i;

      if (config.shuffle && totalCount > 0) {
        this.shuffle(indices, config.seed);
      }

      // Compact 1-byte assignment table (0 = train, 1 = val, 2 = test)
      const assignment = new Uint8Array(totalCount);
      for (let pos = 0; pos < totalCount; pos++) {
        const origIdx = indices[pos];
        if (pos < trainCount) {
          assignment[origIdx] = 0;
        } else if (pos < trainCount + validationCount) {
          assignment[origIdx] = 1;
        } else {
          assignment[origIdx] = 2;
        }
      }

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

      // Pass 2: Stream documents line-by-line directly to destination streams (O(1) memory)
      const dataStream = createReadStream(filePath, { encoding: 'utf-8' });
      const dataRl = readline.createInterface({ input: dataStream, crlfDelay: Infinity });
      let docIdx = 0;

      for await (const line of dataRl) {
        const trimmed = line.trim();
        if (!trimmed) continue;

        let tokens = 0;
        let textContent = '';
        try {
          const doc: CorpusDocument = JSON.parse(trimmed);
          tokens = this.getDocTokens(doc);
          textContent = doc.text || '';
        } catch {
          tokens = Math.max(1, Math.round(trimmed.length / 4.0));
          textContent = trimmed;
        }

        const txtBlock = `<|startofdoc|>\n${textContent}\n<|endofdoc|>\n`;
        const assign = assignment[docIdx++];

        if (assign === 0) {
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
        } else if (assign === 1) {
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

      // Flush remaining batches
      await writeBatch(trainStream, trainBatch);
      await writeBatch(legacyTrainJsonl, legacyTrainBatch);
      await writeBatch(legacyTrainTxt, legacyTrainTxtBatch);

      await writeBatch(valStream, valBatch);
      await writeBatch(legacyValJsonl, legacyValBatch);
      await writeBatch(legacyValTxt, legacyValTxtBatch);

      await writeBatch(testStream, testBatch);
      await writeBatch(legacyTestJsonl, legacyTestBatch);
      await writeBatch(legacyTestTxt, legacyTestTxtBatch);

      await new Promise<void>((resolve) => trainStream.end(() => resolve()));
      await new Promise<void>((resolve) => valStream.end(() => resolve()));
      await new Promise<void>((resolve) => testStream.end(() => resolve()));

      const srcCandidateTokens = srcTrainTokens + srcValTokens + srcTestTokens;

      sourceStatsMap[sourceName] = {
        source: sourceName,
        candidateDocuments: totalCount,
        candidateTokens: srcCandidateTokens,
        trainDocuments: srcTrainDocs,
        trainTokens: srcTrainTokens,
        validationDocuments: srcValDocs,
        validationTokens: srcValTokens,
        testDocuments: srcTestDocs,
        testTokens: srcTestTokens,
      };

      globalCandidateDocs += totalCount;
      globalCandidateTokens += srcCandidateTokens;
      globalTrainDocs += srcTrainDocs;
      globalTrainTokens += srcTrainTokens;
      globalValDocs += srcValDocs;
      globalValTokens += srcValTokens;
      globalTestDocs += srcTestDocs;
      globalTestTokens += srcTestTokens;

      log(`  ✅ ${sourceName.padEnd(16)}: Train: ${srcTrainDocs.toLocaleString()} docs (~${(srcTrainTokens / 1_000_000).toFixed(2)}M) | Val: ${srcValDocs.toLocaleString()} docs (~${(srcValTokens / 1_000_000).toFixed(2)}M) | Test: ${srcTestDocs.toLocaleString()} docs (~${(srcTestTokens / 1_000_000).toFixed(2)}M)`);
    }

    if (legacyTrainJsonl) await new Promise<void>((resolve) => legacyTrainJsonl.end(() => resolve()));
    if (legacyValJsonl) await new Promise<void>((resolve) => legacyValJsonl.end(() => resolve()));
    if (legacyTestJsonl) await new Promise<void>((resolve) => legacyTestJsonl.end(() => resolve()));
    if (legacyTrainTxt) await new Promise<void>((resolve) => legacyTrainTxt.end(() => resolve()));
    if (legacyValTxt) await new Promise<void>((resolve) => legacyValTxt.end(() => resolve()));
    if (legacyTestTxt) await new Promise<void>((resolve) => legacyTestTxt.end(() => resolve()));

    const manifest: SplitManifest = {
      corpusVersion: '1.0.0',
      corpusHash: `sha256-split-${Date.now()}`,
      splitRatios: {
        train: config.trainRatio,
        validation: config.validationRatio,
        test: config.testRatio,
      },
      randomSeed: config.seed,
      timestamp: new Date().toISOString(),
      totalDocumentCount: globalCandidateDocs,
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

    const manifestPath = path.join(config.outputDir, 'split_manifest.json');
    await this.generateManifest(manifest, manifestPath);

    const report: SplitReport = {
      documentsProcessed: globalCandidateDocs,
      trainDocuments: globalTrainDocs,
      validationDocuments: globalValDocs,
      testDocuments: globalTestDocs,
      sources: sourceStatsMap,
      elapsedTimeMs: Date.now() - startTime,
      warnings: [],
      errors: [],
    };

    const reportPath = path.join(config.outputDir, 'split_report.json');
    await this.generateReport(report, reportPath);

    log(`\n======================================================`);
    log(`             📊 SPLIT SUMMARY REPORT                  `);
    log(`======================================================`);
    log(`Total Documents : ${globalCandidateDocs.toLocaleString()} (~${(globalCandidateTokens / 1_000_000).toFixed(2)}M tokens)`);
    log(`Train Partition : ${globalTrainDocs.toLocaleString()} docs (~${(globalTrainTokens / 1_000_000).toFixed(2)}M tokens) [${(config.trainRatio * 100).toFixed(1)}%]`);
    log(`Val Partition   : ${globalValDocs.toLocaleString()} docs (~${(globalValTokens / 1_000_000).toFixed(2)}M tokens) [${(config.validationRatio * 100).toFixed(1)}%]`);
    log(`Test Partition  : ${globalTestDocs.toLocaleString()} docs (~${(globalTestTokens / 1_000_000).toFixed(2)}M tokens) [${(config.testRatio * 100).toFixed(1)}%]`);
    log(`======================================================`);
    log(`Split Manifest saved to "${manifestPath}"\n`);

    return { manifest, report };
  }
}
