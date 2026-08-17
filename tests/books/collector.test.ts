import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import * as os from 'node:os';
import * as crypto from 'node:crypto';
import { LocalBookImporter } from '../../src/plugins/books/importer/localBookImporter.js';
import type { BooksConfig } from '../../src/plugins/books/types/index.js';

describe('Books Collector & Local Importer', () => {
  let tempDir: string;
  let rawOutputDir: string;

  beforeEach(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'books-test-'));
    rawOutputDir = path.join(tempDir, 'output/raw/books');
  });

  afterEach(async () => {
    await fs.rm(tempDir, { recursive: true, force: true });
  });

  it('should scan directories and ingest supported formats (.txt, .md, .html)', async () => {
    const inputDir = path.join(tempDir, 'input_books');
    await fs.mkdir(inputDir, { recursive: true });

    const txtContent = 'Chapter 1: The Beginning\n\nIt was a dark and stormy night.';
    const mdContent = '# Markdown Book\n\n## Chapter 1\n\nSome great story.';
    const unsupportedContent = 'binary blob';

    await fs.writeFile(path.join(inputDir, 'book1.txt'), txtContent, 'utf-8');
    await fs.writeFile(path.join(inputDir, 'book2.md'), mdContent, 'utf-8');
    await fs.writeFile(path.join(inputDir, 'ignore.exe'), unsupportedContent, 'utf-8');

    const config: BooksConfig = {
      remoteLinks: [],
      localSources: [`${inputDir}/**/*`],
      concurrency: 2,
      requestDelayMs: 0,
      requestTimeoutMs: 5000,
      retryCount: 1,
      outputDir: rawOutputDir,
    };

    const importer = new LocalBookImporter(config);
    const results = await importer.importAll(() => {});

    expect(results.length).toBe(2);
    expect(results.every((r) => r.success)).toBe(true);

    const txtResult = results.find((r) => r.sourcePath.endsWith('book1.txt'));
    expect(txtResult).toBeDefined();
    expect(txtResult?.metadata?.format).toBe('txt');

    const expectedHash = crypto.createHash('sha256').update(Buffer.from(txtContent)).digest('hex');
    expect(txtResult?.metadata?.rawSha256).toBe(expectedHash);
  });

  it('should reject unsupported file formats gracefully', async () => {
    const filePath = path.join(tempDir, 'sample.unsupported');
    await fs.writeFile(filePath, 'content', 'utf-8');

    const config: BooksConfig = {
      remoteLinks: [],
      localSources: [],
      concurrency: 1,
      requestDelayMs: 0,
      requestTimeoutMs: 1000,
      retryCount: 0,
      outputDir: rawOutputDir,
    };

    const importer = new LocalBookImporter(config);
    const result = await importer.importFile(filePath, rawOutputDir);

    expect(result.success).toBe(false);
    expect(result.error).toContain('Unsupported file format');
  });
});
