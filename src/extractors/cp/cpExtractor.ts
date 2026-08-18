import fs from 'node:fs/promises';
import path from 'node:path';
import { RawCpDatasetSchema } from '../../plugins/cp/types/index.js';
import { ExtractedCpProblem, ExtractedCpDataset } from './types/index.js';
import { CpExtractorStorage } from './storage/cpExtractorStorage.js';

export type CpExtractProgressCallback = (msg: string) => void;

export class CpExtractor {
  private readonly storage: CpExtractorStorage;

  constructor(
    private readonly inputDir = 'output/raw/cp',
    private readonly outputDir = 'output/extracted/cp'
  ) {
    this.storage = new CpExtractorStorage(this.outputDir);
  }

  public async extract(onProgress?: CpExtractProgressCallback): Promise<{
    totalExtracted: number;
    extractedDatasets: string[];
  }> {
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`🚀 Starting Competitive Programming Extraction Engine...`);
    log(`Input Directory : "${this.inputDir}"`);
    log(`Output Directory: "${this.outputDir}"\n`);

    const extractedDatasets: string[] = [];
    let totalExtracted = 0;

    let files: string[] = [];
    try {
      files = await fs.readdir(this.inputDir);
    } catch {
      log(`No raw CP files found in "${this.inputDir}".`);
      return { totalExtracted: 0, extractedDatasets: [] };
    }

    const jsonFiles = files.filter((f) => f.endsWith('.json'));

    for (const file of jsonFiles) {
      const rawContent = await fs.readFile(path.join(this.inputDir, file), 'utf-8');
      const rawDataset = RawCpDatasetSchema.parse(JSON.parse(rawContent));

      log(`⚙️ Extracting dataset: "${file}" (${rawDataset.problems.length} problems)...`);

      const extractedProblems: ExtractedCpProblem[] = rawDataset.problems.map((prob) => {
        const fullText = `${prob.title}\n${prob.description}\n${prob.solutionEditorial || ''}`;
        const charCount = fullText.length;
        const wordCount = fullText.split(/\s+/).filter(Boolean).length;
        const estimatedTokens = Math.ceil(charCount / 4);

        let difficulty: 'introductory' | 'medium' | 'hard' | 'advanced' = 'medium';
        const cat = prob.category.toLowerCase();
        if (cat.includes('introductory') || cat.includes('basic')) {
          difficulty = 'introductory';
        } else if (cat.includes('advanced') || cat.includes('geometry')) {
          difficulty = 'advanced';
        } else if (cat.includes('tree') || cat.includes('graph') || cat.includes('range')) {
          difficulty = 'hard';
        }

        return {
          ...prob,
          charCount,
          wordCount,
          estimatedTokens,
          difficulty,
        };
      });

      const dataset: ExtractedCpDataset = {
        source: rawDataset.source,
        totalExtracted: extractedProblems.length,
        extractedAt: new Date().toISOString(),
        problems: extractedProblems,
      };

      const savedPath = await this.storage.saveExtractedDataset(file, dataset);
      extractedDatasets.push(savedPath);
      totalExtracted += extractedProblems.length;
      log(`  ✅ Extracted & normalized ${extractedProblems.length} records -> "${savedPath}"`);
    }

    log(`\n======================================================================`);
    log(`            📊 CP EXTRACTION SUMMARY REPORT                          `);
    log(`======================================================================`);
    log(`  Total Problems Extracted: ${totalExtracted.toLocaleString()}`);
    log(`  Extracted Dataset Files : ${extractedDatasets.length}`);
    log(`  Output Directory        : "${this.outputDir}"`);
    log(`======================================================================\n`);

    return {
      totalExtracted,
      extractedDatasets,
    };
  }
}
