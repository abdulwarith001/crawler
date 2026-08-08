import fs from 'node:fs/promises';
import path from 'node:path';
import pLimit from 'p-limit';
import { LanguageDetector } from '../filters/languageDetector.js';
import { BinaryFilter } from '../filters/binaryFilter.js';
import { RawFile } from '../types/index.js';
import { ScannedFile } from '../scanner/repositoryScanner.js';

/**
 * DiskFileReader Responsibility:
 * Reads repository files directly from disk, producing the same RawFile objects
 * expected by downstream pipeline stages (extractors, transformers).
 *
 * - Detects encoding (UTF-8 vs binary)
 * - Normalizes line endings (\r\n → \n) in a single-pass regex
 * - Attaches language metadata via LanguageDetector
 * - Concurrent reading with configurable parallelism
 */
export class DiskFileReader {
  private readonly languageDetector: LanguageDetector;
  private readonly concurrency: number;

  constructor(concurrency: number = 10) {
    this.concurrency = concurrency;
    this.languageDetector = new LanguageDetector();
  }

  /**
   * Reads an array of scanned files from disk concurrently.
   *
   * @param repoDir Absolute path to the repository root
   * @param files Array of ScannedFile objects to read
   * @param onProgress Optional progress callback
   * @returns Array of RawFile objects (identical shape to FileDownloader output)
   */
  public async readFiles(
    repoDir: string,
    files: ScannedFile[],
    onProgress?: (completed: number, total: number, filePath: string) => void
  ): Promise<RawFile[]> {
    const limit = pLimit(this.concurrency);
    const totalCount = files.length;
    let completedCount = 0;

    const readPromises = files.map((scannedFile) =>
      limit(async (): Promise<RawFile | null> => {
        try {
          const rawFile = await this.readSingleFile(scannedFile);
          completedCount++;
          if (onProgress) {
            onProgress(completedCount, totalCount, scannedFile.path);
          }
          return rawFile;
        } catch (err) {
          completedCount++;
          console.warn(
            `[DiskFileReader Warning] Failed to read file "${scannedFile.path}":`,
            err instanceof Error ? err.message : String(err)
          );
          return null;
        }
      })
    );

    const results = await Promise.all(readPromises);
    return results.filter((file): file is RawFile => file !== null);
  }

  /**
   * Reads a single file from disk, detecting encoding and normalizing content.
   */
  private async readSingleFile(scannedFile: ScannedFile): Promise<RawFile | null> {
    const buffer = await fs.readFile(scannedFile.absolutePath);

    // Skip binary files detected by content inspection
    if (BinaryFilter.hasNullBytes(buffer)) {
      return null;
    }

    // Decode as UTF-8 and normalize line endings in a single-pass regex
    let content = buffer.toString('utf-8');
    content = this.normalizeLineEndings(content);

    const language = this.languageDetector.detectLanguage(scannedFile.path);

    return {
      path: scannedFile.path,
      language,
      content,
      sizeBytes: scannedFile.sizeBytes,
    };
  }

  /**
   * Normalizes line endings to Unix-style (\n) in a single regex pass.
   */
  private normalizeLineEndings(content: string): string {
    return content.replace(/\r\n?/g, '\n');
  }
}
