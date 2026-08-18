import fs from 'node:fs/promises';
import path from 'node:path';
import { ExtractedCpDatasetSchema } from '../../extractors/cp/types/index.js';
import { CpDocumentBuilder } from './formatting/cpDocumentBuilder.js';
import { CpJsonlWriter } from './storage/cpJsonlWriter.js';

export type CpTransformProgressCallback = (msg: string) => void;

export class CpTransformer {
  private readonly builder: CpDocumentBuilder;
  private readonly writer: CpJsonlWriter;

  constructor(
    private readonly inputDir = 'output/extracted/cp',
    private readonly outputPath = 'output/transformed/cp.jsonl'
  ) {
    this.builder = new CpDocumentBuilder();
    this.writer = new CpJsonlWriter(this.outputPath);
  }

  public async transform(onProgress?: CpTransformProgressCallback): Promise<{
    totalTransformed: number;
    totalEstimatedTokens: number;
    outputPath: string;
  }> {
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`🚀 Starting Competitive Programming Transformation Engine...`);
    log(`Input Directory : "${this.inputDir}"`);
    log(`Output JSONL    : "${this.outputPath}"\n`);

    let files: string[] = [];
    try {
      files = await fs.readdir(this.inputDir);
    } catch {
      log(`No extracted CP files found in "${this.inputDir}".`);
      return { totalTransformed: 0, totalEstimatedTokens: 0, outputPath: this.outputPath };
    }

    const jsonFiles = files.filter((f) => f.endsWith('.json'));
    await this.writer.open();

    let totalTransformed = 0;
    let totalEstimatedTokens = 0;

    for (const file of jsonFiles) {
      const rawContent = await fs.readFile(path.join(this.inputDir, file), 'utf-8');
      const dataset = ExtractedCpDatasetSchema.parse(JSON.parse(rawContent));

      log(`⚙️ Transforming: "${file}" (${dataset.problems.length} problems)...`);

      for (const prob of dataset.problems) {
        const doc = this.builder.build(prob);
        await this.writer.writeRecord(doc);
        totalTransformed++;
        totalEstimatedTokens += doc.metadata.estimatedTokens;
      }
    }

    await this.writer.close();

    log(`\n======================================================================`);
    log(`            📊 CP TRANSFORMATION SUMMARY REPORT                      `);
    log(`======================================================================`);
    log(`  Total Transformed Problems: ${totalTransformed.toLocaleString()}`);
    log(`  Total Estimated Tokens    : ~${(totalEstimatedTokens / 1_000_000).toFixed(2)} Million tokens (~${totalEstimatedTokens.toLocaleString()} tokens)`);
    log(`  Saved Corpus File         : "${this.outputPath}"`);
    log(`======================================================================\n`);

    return {
      totalTransformed,
      totalEstimatedTokens,
      outputPath: this.outputPath,
    };
  }
}
