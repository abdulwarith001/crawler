import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import { createReadStream } from 'node:fs';
import { SplitterConfig, SplitterConfigInput } from './config/splitterConfig.js';
import { SplitterConfigLoader } from './config/splitterConfigLoader.js';
import { createMulberry32, deterministicShuffle } from './prng/mulberry32.js';
import { SplitterStream } from './storage/splitterStream.js';
import {
  SplitAssignment,
  SplitManifest,
  SplitManifestSchema,
  SplitRatios,
  SplitReport,
  SplitReportSchema,
} from './types/index.js';
import { CorpusDocument, CorpusDocumentSchema } from '../corpus/types/index.js';

export type SplitterProgressCallback = (message: string) => void;

/**
 * Master DatasetSplitter Subsystem & Facade API:
 * Consumes release corpus (corpus.jsonl), performs deterministic shuffling,
 * creates streaming train / validation / test splits in JSONL and TXT formats,
 * and emits split_manifest.json and split_report.json.
 */
export class DatasetSplitter {
  private readonly configLoader: SplitterConfigLoader;
  private readonly streamHelper: SplitterStream;

  constructor(private readonly customConfigLoader?: SplitterConfigLoader) {
    this.configLoader = customConfigLoader || new SplitterConfigLoader();
    this.streamHelper = new SplitterStream();
  }

  /**
   * Helper to load corpus document lines from a JSONL file.
   *
   * @param inputPath Path to corpus.jsonl
   * @returns Array of parsed CorpusDocument objects
   */
  public async loadCorpus(inputPath = 'output/corpus/corpus.jsonl'): Promise<CorpusDocument[]> {
    const fileStream = createReadStream(inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({
      input: fileStream,
      crlfDelay: Infinity,
    });

    const docs: CorpusDocument[] = [];
    for await (const line of rl) {
      if (line && line.trim()) {
        try {
          const raw = JSON.parse(line.trim());
          docs.push(CorpusDocumentSchema.parse(raw));
        } catch {
          // Ignore invalid lines
        }
      }
    }

    return docs;
  }

  /**
   * Performs deterministic shuffling on an array or typed array of indices using a random seed.
   *
   * @param indices Array or Uint32Array of indices
   * @param seed Random seed integer (default 42)
   * @returns Shuffled indices
   */
  public shuffle<T extends ArrayLike<number> | any[]>(indices: T, seed = 42): T {
    return deterministicShuffle(indices, seed);
  }

  /**
   * Calculates document counts for train, validation, and test splits.
   *
   * @param totalCount Total document count
   * @param ratios Split ratios object
   * @returns Object containing trainCount, valCount, testCount
   */
  public split(
    totalCount: number,
    ratios: SplitRatios = { train: 0.9, validation: 0.05, test: 0.05 }
  ): { trainCount: number; validationCount: number; testCount: number } {
    const trainCount = Math.floor(totalCount * ratios.train);
    const validationCount = Math.floor(totalCount * ratios.validation);
    const testCount = totalCount - trainCount - validationCount;

    return { trainCount, validationCount, testCount };
  }

  /**
   * Writes an array of CorpusDocument objects to a JSONL file.
   *
   * @param docs Array of CorpusDocument objects
   * @param targetPath Target JSONL output file path
   */
  public async writeJSONL(docs: CorpusDocument[], targetPath: string): Promise<void> {
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    const lines = docs.map((d) => JSON.stringify(d)).join('\n') + (docs.length > 0 ? '\n' : '');
    await fs.writeFile(targetPath, lines, 'utf-8');
  }

  /**
   * Writes plain text of CorpusDocument objects separated by <|endofdoc|> to a TXT file.
   *
   * @param docs Array of CorpusDocument objects
   * @param targetPath Target TXT output file path
   */
  public async writeTXT(docs: CorpusDocument[], targetPath: string): Promise<void> {
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    const textBlocks = docs.map((d) => this.streamHelper.formatTXTDocument(d.text)).join('');
    await fs.writeFile(targetPath, textBlocks, 'utf-8');
  }

  /**
   * Generates and writes split_manifest.json.
   */
  public async generateManifest(
    manifest: SplitManifest,
    targetPath = 'output/datasets/split_manifest.json'
  ): Promise<string> {
    const validated = SplitManifestSchema.parse(manifest);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  /**
   * Generates and writes split_report.json.
   */
  public async generateReport(
    report: SplitReport,
    targetPath = 'output/datasets/split_report.json'
  ): Promise<string> {
    const validated = SplitReportSchema.parse(report);
    await fs.mkdir(path.dirname(targetPath), { recursive: true });
    await fs.writeFile(targetPath, JSON.stringify(validated, null, 2), 'utf-8');
    return targetPath;
  }

  /**
   * Runs end-to-end dataset splitting process on corpusInputPath.
   *
   * @param inputConfig Partial SplitterConfigInput
   * @param onProgress Logging callback
   * @returns Object containing manifest and report
   */
  public async splitCorpus(
    inputConfig?: SplitterConfigInput,
    onProgress?: SplitterProgressCallback
  ): Promise<{ manifest: SplitManifest; report: SplitReport }> {
    const startTime = Date.now();
    const config = this.configLoader.load(inputConfig);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`Starting Dataset Splitter...`);
    log(`Input Corpus  : "${config.inputPath}"`);
    log(`Output Dir    : "${config.outputDir}"`);
    log(`Split Ratios  : Train ${(config.trainRatio * 100).toFixed(1)}%, Val ${(config.validationRatio * 100).toFixed(1)}%, Test ${(config.testRatio * 100).toFixed(1)}%`);
    log(`Random Seed   : ${config.seed} (Shuffle: ${config.shuffle})`);

    const warnings: string[] = [];
    const errors: string[] = [];

    // Pass 1: Count total corpus lines
    log(`Scanning corpus dataset lines (Pass 1)...`);
    const totalDocumentCount = await this.streamHelper.countCorpusLines(config.inputPath);
    log(`Total Documents Found: ${totalDocumentCount}`);

    if (totalDocumentCount === 0) {
      warnings.push(`Input corpus at "${config.inputPath}" contains 0 documents.`);
    }

    // Compute split ratios
    const { trainCount, validationCount, testCount } = this.split(totalDocumentCount, {
      train: config.trainRatio,
      validation: config.validationRatio,
      test: config.testRatio,
    });

    // Generate indices and assignment map
    const indices = new Uint32Array(totalDocumentCount);
    for (let i = 0; i < totalDocumentCount; i++) {
      indices[i] = i;
    }

    if (config.shuffle && totalDocumentCount > 0) {
      log(`Performing deterministic shuffle with seed=${config.seed}...`);
      this.shuffle(indices, config.seed);
    }

    // Map shuffled position to split assignment (0 = train, 1 = validation, 2 = test)
    const assignmentMap = new Uint8Array(totalDocumentCount);
    for (let pos = 0; pos < totalDocumentCount; pos++) {
      const origIndex = indices[pos];
      if (pos < trainCount) {
        assignmentMap[origIndex] = 0; // train
      } else if (pos < trainCount + validationCount) {
        assignmentMap[origIndex] = 1; // validation
      } else {
        assignmentMap[origIndex] = 2; // test
      }
    }

    // Open split output file handles
    log(`Writing split datasets (Pass 2 streaming)...`);
    const handles = await this.streamHelper.initSplitHandles(config.outputDir);

    let currentTrainCount = 0;
    let currentValCount = 0;
    let currentTestCount = 0;

    const fileStream = createReadStream(config.inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({
      input: fileStream,
      crlfDelay: Infinity,
    });

    let lineIndex = 0;
    for await (const line of rl) {
      if (!line || !line.trim()) continue;

      if (lineIndex > 0 && (lineIndex % 5000 === 0 || lineIndex === totalDocumentCount - 1)) {
        const pct = ((lineIndex / Math.max(1, totalDocumentCount)) * 100).toFixed(1);
        log(`  [Pass 2 Streaming] ${lineIndex.toLocaleString()} / ${totalDocumentCount.toLocaleString()} docs written (${pct}%)...`);
      }

      const code = assignmentMap[lineIndex] || 0;
      let targetAssignment: SplitAssignment = 'train';
      if (code === 1) targetAssignment = 'validation';
      else if (code === 2) targetAssignment = 'test';

      const jsonlHandle = handles.jsonl[targetAssignment];
      const txtHandle = handles.txt[targetAssignment];

      // 1. Write raw line to canonical JSONL
      await jsonlHandle.write(`${line.trim()}\n`, null, 'utf-8');

      // 2. Extract text and write to TXT
      try {
        const rawObj = JSON.parse(line.trim());
        const text = rawObj.text || '';
        const txtBlock = this.streamHelper.formatTXTDocument(text);
        await txtHandle.write(txtBlock, null, 'utf-8');
      } catch (err: any) {
        errors.push(`Failed parsing line ${lineIndex} JSON: ${err?.message || String(err)}`);
      }

      if (targetAssignment === 'train') currentTrainCount++;
      else if (targetAssignment === 'validation') currentValCount++;
      else currentTestCount++;

      lineIndex++;
    }

    // Close file handles
    await this.streamHelper.closeHandles(handles);

    // Fetch corpus release metadata
    const { corpusVersion, corpusHash } = await this.streamHelper.getCorpusMetadata(config.inputPath);

    const generatedFiles = [
      path.join(config.outputDir, 'jsonl', 'train.jsonl'),
      path.join(config.outputDir, 'jsonl', 'validation.jsonl'),
      path.join(config.outputDir, 'jsonl', 'test.jsonl'),
      path.join(config.outputDir, 'txt', 'train.txt'),
      path.join(config.outputDir, 'txt', 'validation.txt'),
      path.join(config.outputDir, 'txt', 'test.txt'),
      path.join(config.outputDir, 'split_manifest.json'),
      path.join(config.outputDir, 'split_report.json'),
    ];

    const manifest: SplitManifest = {
      corpusVersion,
      corpusHash,
      splitRatios: {
        train: config.trainRatio,
        validation: config.validationRatio,
        test: config.testRatio,
      },
      randomSeed: config.seed,
      timestamp: new Date().toISOString(),
      totalDocumentCount,
      trainCount: currentTrainCount,
      validationCount: currentValCount,
      testCount: currentTestCount,
      generatedFiles,
    };

    const manifestPath = path.join(config.outputDir, 'split_manifest.json');
    await this.generateManifest(manifest, manifestPath);

    const elapsedTimeMs = Date.now() - startTime;
    const report: SplitReport = {
      documentsProcessed: totalDocumentCount,
      trainDocuments: currentTrainCount,
      validationDocuments: currentValValCount(currentValCount),
      testDocuments: currentTestCount,
      elapsedTimeMs,
      warnings,
      errors,
    };

    const reportPath = path.join(config.outputDir, 'split_report.json');
    await this.generateReport(report, reportPath);

    log(`\nDataset Splitting Complete:`);
    log(`Train Documents : ${currentTrainCount}`);
    log(`Val Documents   : ${currentValCount}`);
    log(`Test Documents  : ${currentTestCount}`);
    log(`Output Directory: "${config.outputDir}"`);
    log(`Saved Manifest  : "${manifestPath}"`);
    log(`Saved Report    : "${reportPath}"\n`);

    return { manifest, report };
  }
}

function currentValValCount(val: number): number {
  return val;
}
