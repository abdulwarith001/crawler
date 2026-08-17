import fs from 'fs/promises';
import path from 'path';
import type { RawRedditSubmission } from '../../plugins/reddit/types/index.js';
import { RedditThreadParser } from './parsers/threadParser.js';

export interface RedditExtractorOptions {
  rawDir?: string;
  outputDir?: string;
}

export class RedditExtractor {
  private rawDir: string;
  private outputDir: string;

  constructor(options?: RedditExtractorOptions) {
    this.rawDir = options?.rawDir || 'output/raw/reddit';
    this.outputDir = options?.outputDir || 'output/extracted/reddit';
  }

  public async extractAll(log: (msg: string) => void = console.log): Promise<number> {
    log(`[REDDIT EXTRACTOR] 🚀 Starting Reddit extraction from "${this.rawDir}" -> "${this.outputDir}"...`);

    try {
      await fs.access(this.rawDir);
    } catch {
      log(`[REDDIT EXTRACTOR] ⚠️ Raw directory "${this.rawDir}" does not exist. Run "npm run collect:reddit" first.`);
      return 0;
    }

    await fs.mkdir(this.outputDir, { recursive: true });

    const files = await fs.readdir(this.rawDir);
    const jsonFiles = files.filter((f) => f.endsWith('.json'));

    if (jsonFiles.length === 0) {
      log(`[REDDIT EXTRACTOR] ⚠️ No JSON files found in "${this.rawDir}".`);
      return 0;
    }

    let totalExtracted = 0;

    for (const file of jsonFiles) {
      const filePath = path.join(this.rawDir, file);
      const rawContent = await fs.readFile(filePath, 'utf-8');
      
      let submissions: RawRedditSubmission[] = [];
      try {
        submissions = JSON.parse(rawContent);
      } catch (err: any) {
        log(`[REDDIT EXTRACTOR] ⚠️ Failed to parse "${file}": ${err.message}`);
        continue;
      }

      const extractedRecords: string[] = [];

      for (const sub of submissions) {
        const parsed = RedditThreadParser.parse(sub);
        if (parsed) {
          extractedRecords.push(JSON.stringify(parsed));
        }
      }

      const outFileName = file.replace(/\.json$/, '.jsonl');
      const outFilePath = path.join(this.outputDir, outFileName);

      if (extractedRecords.length > 0) {
        await fs.writeFile(outFilePath, extractedRecords.join('\n') + '\n', 'utf-8');
        log(`[REDDIT EXTRACTOR] ✅ Extracted ${extractedRecords.length} threads into "${outFilePath}"`);
        totalExtracted += extractedRecords.length;
      }
    }

    log(`[REDDIT EXTRACTOR] 🎉 Extraction complete. Total extracted records: ${totalExtracted}`);
    return totalExtracted;
  }
}
