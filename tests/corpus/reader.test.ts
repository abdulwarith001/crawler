import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusReader } from '../../src/corpus/storage/reader.js';

describe('CorpusReader Subsystem', () => {
  const testDir = 'output/test_corpus_reader_input';

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
    await fs.mkdir(testDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('should discover validated dataset files while ignoring non-dataset files', async () => {
    await fs.writeFile(path.join(testDir, 'github.jsonl'), '{"id":"1"}\n', 'utf-8');
    await fs.writeFile(path.join(testDir, 'documentation.json'), '{"id":"2"}\n', 'utf-8');
    await fs.writeFile(path.join(testDir, 'rejected.jsonl'), '{"id":"rejected"}\n', 'utf-8');
    await fs.writeFile(path.join(testDir, 'validation-report.json'), '{"total":1}\n', 'utf-8');

    const reader = new CorpusReader();
    const discovered = await reader.discoverFiles(testDir);

    expect(discovered.map((d) => d.filename)).toContain('github.jsonl');
    expect(discovered.map((d) => d.filename)).toContain('documentation.json');
    expect(discovered.map((d) => d.filename)).not.toContain('rejected.jsonl');
    expect(discovered.map((d) => d.filename)).not.toContain('validation-report.json');
  });

  it('should read and parse JSONL records from a dataset file', async () => {
    const jsonlContent = [
      JSON.stringify({ id: 'rec-1', text: 'Hello' }),
      JSON.stringify({ id: 'rec-2', text: 'World' }),
    ].join('\n');

    const filePath = path.join(testDir, 'sample.jsonl');
    await fs.writeFile(filePath, jsonlContent, 'utf-8');

    const reader = new CorpusReader();
    const records = await reader.readRecords(filePath);

    expect(records).toHaveLength(2);
    expect(records[0].id).toBe('rec-1');
    expect(records[1].text).toBe('World');
  });
});
