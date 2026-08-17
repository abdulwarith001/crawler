import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import * as os from 'node:os';
import * as crypto from 'node:crypto';
import { BookTransformer } from '../../src/transformers/books/bookTransformer.js';
import { BooksAdapter } from '../../src/corpus/adapters/booksAdapter.js';
import { CorpusBuilder } from '../../src/corpus/corpusBuilder.js';
import type { ExtractedBook } from '../../src/plugins/books/types/index.js';

describe('Books Transformer, Deduplication & Corpus Integration', () => {
  let tempDir: string;

  beforeEach(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'books-trans-test-'));
  });

  afterEach(async () => {
    await fs.rm(tempDir, { recursive: true, force: true });
  });

  it('should transform extracted books to JSONL with fullText preservation', async () => {
    const extractedDir = path.join(tempDir, 'extracted');
    const transformedDir = path.join(tempDir, 'transformed');
    await fs.mkdir(extractedDir, { recursive: true });

    const fullText = '# The Odyssey\n\n## Book I\n\nSing in me, Muse, and through me tell the story.';
    const contentSha256 = crypto.createHash('sha256').update(fullText).digest('hex');

    const extractedBook: ExtractedBook = {
      id: 'book_odyssey_1',
      type: 'book',
      metadata: {
        title: 'The Odyssey',
        author: 'Homer',
        language: 'en',
        format: 'txt',
        contentSha256,
      },
      chapters: [{ title: 'Book I', content: 'Sing in me, Muse, and through me tell the story.' }],
      fullText,
      provenance: {
        sourceType: 'local',
        sourcePath: '/path/to/odyssey.txt',
        retrievedAt: new Date().toISOString(),
        rawSha256: 'raw_hash_123',
        fileSizeBytes: 1024,
        format: 'txt',
        originalFileName: 'odyssey.txt',
      },
      extractedAt: new Date().toISOString(),
    };

    await fs.writeFile(path.join(extractedDir, 'book1.json'), JSON.stringify(extractedBook, null, 2), 'utf-8');

    const transformer = new BookTransformer(extractedDir, transformedDir);
    const summary = await transformer.transformAll(() => {});

    expect(summary.successful).toBe(1);
    expect(summary.totalWords).toBeGreaterThan(0);
    expect(summary.totalEstimatedTokens).toBeGreaterThan(0);

    const jsonlContent = await fs.readFile(path.join(transformedDir, 'books.jsonl'), 'utf-8');
    const records = jsonlContent.trim().split('\n').map((l) => JSON.parse(l));

    expect(records.length).toBe(1);
    expect(records[0].title).toBe('The Odyssey');
    expect(records[0].fullText).toBe(fullText); // 100% exact match
    expect(records[0].metadata.contentSha256).toBe(contentSha256);
  });

  it('should support BooksAdapter in CorpusBuilder', () => {
    const adapter = new BooksAdapter();
    const mockBookRecord = {
      id: 'book_123',
      type: 'book',
      title: 'Moby Dick',
      fullText: 'Call me Ishmael.',
      metadata: {
        author: 'Herman Melville',
        format: 'txt',
        contentSha256: 'sha_moby_dick',
      },
    };

    expect(adapter.supports(mockBookRecord)).toBe(true);

    const corpusDoc = adapter.transform(mockBookRecord);
    expect(corpusDoc.source).toBe('books');
    expect(corpusDoc.title).toBe('Moby Dick');
    expect(corpusDoc.text).toBe('Call me Ishmael.');
    expect(corpusDoc.metadata.author).toBe('Herman Melville');
  });

  it('should integrate BooksAdapter into CorpusBuilder instance by default', () => {
    const builder = new CorpusBuilder();
    const mockBookRecord = {
      id: 'book_123',
      source: 'books',
      title: 'Dracula',
      fullText: 'Left Munich at 8:35 P. M.',
    };

    const selectedAdapter = builder['registry'].selectAdapter(mockBookRecord);
    expect(selectedAdapter).toBeDefined();
    expect(selectedAdapter?.plugin).toBe('books');
  });
});
