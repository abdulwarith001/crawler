import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {
  ExtractedBookSchema,
  TransformedBookDocumentSchema,
  type ExtractedBook,
  type TransformedBookDocument,
} from '../../plugins/books/types/index.js';
import { ChapterDocumentBuilder } from './formatting/chapterDocumentBuilder.js';

export interface BookTransformationSummary {
  documentsProcessed: number;
  successful: number;
  failed: number;
  totalWords: number;
  totalCharacters: number;
  totalEstimatedTokens: number;
  outputFilePath: string;
}

export class BookTransformer {
  private extractedDir: string;
  private outputDir: string;

  constructor(
    extractedDir: string = 'output/extracted/books',
    outputDir: string = 'output/transformed/books'
  ) {
    this.extractedDir = extractedDir;
    this.outputDir = outputDir;
  }

  async transformAll(log: (msg: string) => void = console.log): Promise<BookTransformationSummary> {
    log('\n========================================');
    log('  Starting Book Transformation Pipeline');
    log('========================================');
    log(`  Extracted Input : "${this.extractedDir}"`);
    log(`  Transformed Out : "${this.outputDir}"`);
    log('========================================\n');

    await fs.mkdir(this.outputDir, { recursive: true });
    const outputFilePath = path.join(this.outputDir, 'books.jsonl');

    // Clean prior output file
    await fs.writeFile(outputFilePath, '', 'utf-8');

    const jsonFiles: string[] = [];
    try {
      const entries = await fs.readdir(this.extractedDir, { withFileTypes: true });
      for (const entry of entries) {
        if (entry.isFile() && entry.name.endsWith('.json') && !entry.name.startsWith('.')) {
          jsonFiles.push(path.join(this.extractedDir, entry.name));
        }
      }
    } catch {
      // Extracted dir might not exist yet
    }

    log(`Found ${jsonFiles.length} extracted book file(s) to transform.`);

    let successful = 0;
    let failed = 0;
    let totalWords = 0;
    let totalCharacters = 0;
    let totalEstimatedTokens = 0;

    for (const jsonPath of jsonFiles) {
      const fileName = path.basename(jsonPath);
      try {
        const raw = await fs.readFile(jsonPath, 'utf-8');
        const parsed = JSON.parse(raw);
        const extracted: ExtractedBook = ExtractedBookSchema.parse(parsed);

        const transformed: TransformedBookDocument = ChapterDocumentBuilder.build(extracted);
        TransformedBookDocumentSchema.parse(transformed);

        // Append line to JSONL file
        const line = JSON.stringify(transformed) + '\n';
        await fs.appendFile(outputFilePath, line, 'utf-8');

        successful++;
        totalWords += transformed.metadata.wordCount;
        totalCharacters += transformed.metadata.characterCount;
        totalEstimatedTokens += transformed.metadata.estimatedTokens;

        log(`[BookTransformer] ✅ Transformed "${transformed.title}" (~${transformed.metadata.estimatedTokens.toLocaleString()} est. tokens)`);
      } catch (err: any) {
        failed++;
        log(`[BookTransformer] ❌ Failed to transform "${fileName}": ${err.message || String(err)}`);
      }
    }

    const summary: BookTransformationSummary = {
      documentsProcessed: jsonFiles.length,
      successful,
      failed,
      totalWords,
      totalCharacters,
      totalEstimatedTokens,
      outputFilePath,
    };

    log('\n========================================');
    log('  Book Transformation Summary');
    log('========================================');
    log(`  Processed Documents  : ${summary.documentsProcessed}`);
    log(`  Successfully Saved   : ${summary.successful}`);
    log(`  Failed               : ${summary.failed}`);
    log(`  Total Words Preserved: ${summary.totalWords.toLocaleString()}`);
    log(`  Total Characters     : ${summary.totalCharacters.toLocaleString()}`);
    log(`  Estimated Tokens     : ~${summary.totalEstimatedTokens.toLocaleString()}`);
    log(`  JSONL Output File    : "${outputFilePath}"`);
    log('========================================\n');

    return summary;
  }
}
