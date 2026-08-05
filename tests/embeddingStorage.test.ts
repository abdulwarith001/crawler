import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { EmbeddingReader } from '../src/storage/embeddingReader.js';
import { EmbeddingWriter } from '../src/storage/embeddingWriter.js';
import { VectorDocument } from '../src/types/embedding.js';

describe('Embedding Storage Layer', () => {
  const testStorageDir = path.join(process.cwd(), 'tests', 'storage_embed_tmp');
  const testInputFile = path.join(testStorageDir, 'cleaned.json');
  const testOutputFile = path.join(testStorageDir, 'embeddings.json');

  beforeEach(async () => {
    try {
      await fs.rm(testStorageDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  afterEach(async () => {
    try {
      await fs.rm(testStorageDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should read cleaned JSON dataset accurately', async () => {
    await fs.mkdir(testStorageDir, { recursive: true });
    await fs.writeFile(
      testInputFile,
      JSON.stringify([{ title: 'Doc 1', content: 'Text 1' }]),
      'utf-8'
    );

    const reader = new EmbeddingReader();
    const records = await reader.read(testInputFile);

    expect(records.length).toBe(1);
    expect(records[0].title).toBe('Doc 1');
  });

  it('should throw descriptive error when reading non-existent file', async () => {
    const reader = new EmbeddingReader();
    await expect(reader.read(path.join(testStorageDir, 'nonexistent.json'))).rejects.toThrow(
      'Cleaned dataset file not found'
    );
  });

  it('should write pretty-printed VectorDocument array to disk', async () => {
    const writer = new EmbeddingWriter();
    const vecDocs: VectorDocument[] = [
      {
        id: 'article-001-1',
        text: 'Sample text chunk',
        embedding: [0.012, -0.42, 0.91],
        metadata: { title: 'Sample' },
      },
    ];

    await writer.write(testOutputFile, vecDocs);

    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    const parsed = JSON.parse(fileContent) as VectorDocument[];

    expect(parsed.length).toBe(1);
    expect(parsed[0].id).toBe('article-001-1');
    expect(parsed[0].embedding).toEqual([0.012, -0.42, 0.91]);
    expect(fileContent).toContain('\n  {\n'); // Verify pretty formatting
  });
});
