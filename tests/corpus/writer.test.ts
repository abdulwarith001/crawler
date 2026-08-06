import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusWriter } from '../../src/corpus/storage/writer.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('CorpusWriter Subsystem', () => {
  const testOutputPath = 'output/test_corpus_writer/corpus.jsonl';

  beforeEach(async () => {
    await fs.rm(path.dirname(testOutputPath), { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(path.dirname(testOutputPath), { recursive: true, force: true });
  });

  it('should initialize and overwrite output corpus file', async () => {
    const writer = new CorpusWriter();
    await writer.initCorpusFile(testOutputPath);

    const exists = await fs.stat(testOutputPath).then(() => true).catch(() => false);
    expect(exists).toBe(true);

    const content = await fs.readFile(testOutputPath, 'utf-8');
    expect(content).toBe('');
  });

  it('should write individual and batch CorpusDocument objects as JSONL', async () => {
    const writer = new CorpusWriter();
    await writer.initCorpusFile(testOutputPath);

    const doc1: CorpusDocument = {
      id: 'doc-1',
      source: 'github',
      plugin: 'github',
      title: 'main.ts',
      text: 'const x = 1;',
      metadata: { repository: 'owner/repo' },
    };

    const doc2: CorpusDocument = {
      id: 'doc-2',
      source: 'wikipedia',
      plugin: 'wikipedia',
      title: 'Article',
      text: 'Summary text',
      metadata: { url: 'https://en.wikipedia.org/wiki/Article' },
    };

    await writer.writeDocument(doc1, testOutputPath);
    await writer.writeDocuments([doc2], testOutputPath);

    const content = await fs.readFile(testOutputPath, 'utf-8');
    const lines = content.trim().split('\n');
    expect(lines).toHaveLength(2);

    const parsed1 = JSON.parse(lines[0]);
    expect(parsed1.id).toBe('doc-1');
    expect(parsed1.metadata.repository).toBe('owner/repo');

    const parsed2 = JSON.parse(lines[1]);
    expect(parsed2.id).toBe('doc-2');
    expect(parsed2.plugin).toBe('wikipedia');
  });
});
