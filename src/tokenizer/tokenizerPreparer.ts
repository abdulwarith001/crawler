import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import crypto from 'node:crypto';
import { TokenizerPreparationConfig } from './config/tokenizerPreparationConfig.js';

interface SourceManifestInfo {
  targetTokens: number;
  selectedDocuments: number;
  actualEstimatedTokens: number;
  totalSourceTokens: number;
  samplingRatePct: string;
}

export interface TokenizerPreparationManifest {
  version: string;
  timestamp: string;
  seed: number;
  targetEstimatedTokens: number;
  actualEstimatedTokens: number;
  totalDocuments: number;
  sources: Record<string, SourceManifestInfo>;
  selectionReportSha256?: string;
  outputFiles: {
    text: string;
    jsonl: string;
  };
}

/**
 * High-performance deterministic Mulberry32 Pseudo-Random Number Generator.
 */
class SeededRandom {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  public next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
}

export class TokenizerPreparer {
  constructor(private readonly config: TokenizerPreparationConfig) {}

  public async prepare(): Promise<TokenizerPreparationManifest> {
    console.log('======================================================');
    console.log('       🎯 TOKENIZER CORPUS PREPARATION ENGINE         ');
    console.log('======================================================');
    console.log(`Input Selected Dir : "${this.config.inputDir}"`);
    console.log(`Target Tokens      : ~${(this.config.targetTokens / 1_000_000).toFixed(1)}M (${this.config.targetTokens.toLocaleString()})`);
    console.log(`Output Directory   : "${this.config.outputDir}"`);
    console.log(`Random Seed        : ${this.config.seed}`);
    console.log('======================================================\n');

    await fsp.mkdir(this.config.outputDir, { recursive: true });

    // 1. Load Selection Report if available to derive exact source distributions
    let selectionReport: any = null;
    let reportSha256: string | undefined;

    if (fs.existsSync(this.config.selectionReportPath)) {
      try {
        const raw = await fsp.readFile(this.config.selectionReportPath, 'utf-8');
        selectionReport = JSON.parse(raw);
        reportSha256 = crypto.createHash('sha256').update(raw).digest('hex');
      } catch (err) {
        console.warn(`[Warning] Could not load selection report at '${this.config.selectionReportPath}': ${err}`);
      }
    }

    // 2. Discover source files in output/selected/
    const files = (await fsp.readdir(this.config.inputDir))
      .filter((f) => f.endsWith('.jsonl') && !f.includes('duplicate') && !f.includes('manifest'))
      .sort();

    if (files.length === 0) {
      throw new Error(`No source .jsonl files found in "${this.config.inputDir}"`);
    }

    // 3. Determine source token totals
    const sourceTokenTotals: Record<string, number> = {};
    let grandTotalTokens = 0;

    for (const file of files) {
      const sourceName = file.replace('.jsonl', '');
      let tokens = 0;

      if (selectionReport?.sources?.[sourceName]?.selectedTokens) {
        tokens = selectionReport.sources[sourceName].selectedTokens;
      } else {
        // Quick scan if report not available
        tokens = await this.quickCountTokens(path.join(this.config.inputDir, file));
      }

      sourceTokenTotals[sourceName] = tokens;
      grandTotalTokens += tokens;
    }

    // 4. Calculate source target budgets proportionally
    const sourceTargets: Record<string, number> = {};
    for (const [src, total] of Object.entries(sourceTokenTotals)) {
      if (this.config.sourceOverrides[src]) {
        sourceTargets[src] = this.config.sourceOverrides[src];
      } else {
        const ratio = total / Math.max(1, grandTotalTokens);
        sourceTargets[src] = Math.round(this.config.targetTokens * ratio);
      }
    }

    console.log('📊 Source Allocation Budgets:');
    for (const [src, target] of Object.entries(sourceTargets)) {
      const total = sourceTokenTotals[src];
      const pct = ((target / Math.max(1, total)) * 100).toFixed(2);
      console.log(`  • ${src.padEnd(16)}: Target ~${(target / 1_000_000).toFixed(2)}M / ${(total / 1_000_000).toFixed(2)}M tokens (${pct}% sample)`);
    }
    console.log('------------------------------------------------------\n');

    // 5. Open output writers with backpressure protection
    const outTxtPath = path.join(this.config.outputDir, 'train.txt');
    const outJsonlPath = path.join(this.config.outputDir, 'train.jsonl');

    const txtStream = fs.createWriteStream(outTxtPath, { encoding: 'utf-8', highWaterMark: 1024 * 1024 });
    const jsonlStream = fs.createWriteStream(outJsonlPath, { encoding: 'utf-8', highWaterMark: 1024 * 1024 });

    const safeWrite = async (stream: fs.WriteStream, data: string) => {
      if (!stream.write(data)) {
        await new Promise<void>((resolve) => stream.once('drain', () => resolve()));
      }
    };

    const manifestSources: Record<string, SourceManifestInfo> = {};
    let totalSampledDocs = 0;
    let totalSampledTokens = 0;

    // 6. Stream and sample each source deterministically
    for (const file of files) {
      const sourceName = file.replace('.jsonl', '');
      const srcTargetTokens = sourceTargets[sourceName] || 0;
      const srcTotalTokens = sourceTokenTotals[sourceName] || 1;
      const filePath = path.join(this.config.inputDir, file);

      console.log(`Sampling source "${sourceName}" from "${file}"...`);

      const rng = new SeededRandom(this.config.seed + this.hashString(sourceName));
      const sampleRate = Math.min(1.0, (srcTargetTokens * 1.05) / srcTotalTokens); // 5% buffer

      const rl = readline.createInterface({
        input: fs.createReadStream(filePath, { encoding: 'utf-8', highWaterMark: 1024 * 1024 }),
        crlfDelay: Infinity,
      });

      let srcSampledDocs = 0;
      let srcSampledTokens = 0;

      for await (const line of rl) {
        if (!line.trim()) continue;

        // Deterministic sampling check
        if (rng.next() <= sampleRate) {
          const doc = JSON.parse(line);
          const text = doc.text || '';
          const estimatedTokens = doc.metadata?.estimatedTokens || Math.round(text.length / 4);

          // Write plain text with clean boundary
          await safeWrite(txtStream, `${text.trim()}\n\n<|endofdoc|>\n\n`);

          // Write provenance JSONL
          const jsonlDoc = {
            id: doc.id,
            source: doc.source || sourceName,
            language: doc.language || doc.metadata?.language,
            title: doc.title || doc.metadata?.title,
            estimatedTokens,
            text,
          };
          await safeWrite(jsonlStream, JSON.stringify(jsonlDoc) + '\n');

          srcSampledDocs++;
          srcSampledTokens += estimatedTokens;

          if (srcSampledTokens >= srcTargetTokens) {
            break;
          }
        }
      }

      const pctSampled = ((srcSampledTokens / Math.max(1, srcTotalTokens)) * 100).toFixed(2);
      console.log(`  ✅ ${sourceName.padEnd(16)}: Sampled ${srcSampledDocs.toLocaleString()} docs (~${(srcSampledTokens / 1_000_000).toFixed(2)}M tokens | ${pctSampled}%)`);

      manifestSources[sourceName] = {
        targetTokens: srcTargetTokens,
        selectedDocuments: srcSampledDocs,
        actualEstimatedTokens: srcSampledTokens,
        totalSourceTokens: srcTotalTokens,
        samplingRatePct: `${pctSampled}%`,
      };

      totalSampledDocs += srcSampledDocs;
      totalSampledTokens += srcSampledTokens;
    }

    // Close streams
    await new Promise<void>((resolve) => txtStream.end(() => resolve()));
    await new Promise<void>((resolve) => jsonlStream.end(() => resolve()));

    // 7. Write Tokenizer Manifest
    const manifest: TokenizerPreparationManifest = {
      version: '1.0.0',
      timestamp: new Date().toISOString(),
      seed: this.config.seed,
      targetEstimatedTokens: this.config.targetTokens,
      actualEstimatedTokens: totalSampledTokens,
      totalDocuments: totalSampledDocs,
      sources: manifestSources,
      selectionReportSha256: reportSha256,
      outputFiles: {
        text: outTxtPath,
        jsonl: outJsonlPath,
      },
    };

    const manifestPath = path.join(this.config.outputDir, 'tokenizer_manifest.json');
    await fsp.writeFile(manifestPath, JSON.stringify(manifest, null, 2), 'utf-8');

    console.log('\n======================================================');
    console.log('      🎉 TOKENIZER CORPUS SAMPLING SUMMARY            ');
    console.log('======================================================');
    console.log(`Total Sampled Documents : ${totalSampledDocs.toLocaleString()}`);
    console.log(`Total Estimated Tokens  : ~${(totalSampledTokens / 1_000_000).toFixed(2)}M tokens (~${totalSampledTokens.toLocaleString()})`);
    console.log(`Plain Text Corpus       : "${outTxtPath}"`);
    console.log(`Provenance JSONL        : "${outJsonlPath}"`);
    console.log(`Manifest File           : "${manifestPath}"`);
    console.log('======================================================\n');

    return manifest;
  }

  private hashString(str: string): number {
    let hash = 0;
    for (let i = 0; i < str.length; i++) {
      hash = (Math.imul(31, hash) + str.charCodeAt(i)) | 0;
    }
    return hash >>> 0;
  }

  private async quickCountTokens(filePath: string): Promise<number> {
    let tokens = 0;
    const rl = readline.createInterface({
      input: fs.createReadStream(filePath, { encoding: 'utf-8' }),
      crlfDelay: Infinity,
    });
    for await (const line of rl) {
      if (!line.trim()) continue;
      try {
        const doc = JSON.parse(line);
        tokens += doc.metadata?.estimatedTokens || Math.round((doc.text?.length || 0) / 4);
      } catch {
        // skip corrupted line
      }
    }
    return tokens;
  }
}
