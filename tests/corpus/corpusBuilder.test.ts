import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusBuilder } from '../../src/corpus/corpusBuilder.js';

describe('CorpusBuilder Master Orchestrator Integration Tests', () => {
  const testInputDir = 'output/test_corpus_builder_validated';
  const testOutputPath = 'output/test_corpus_builder_output/corpus.jsonl';

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(path.dirname(testOutputPath), { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(path.dirname(testOutputPath), { recursive: true, force: true });
  });

  it('should discover validated datasets, apply adapters, and merge into output corpus.jsonl', async () => {
    await fs.mkdir(testInputDir, { recursive: true });

    const ghLines = [
      JSON.stringify({
        id: 'gh-1',
        source: 'github',
        title: 'vitejs/vite - README.md',
        repository: 'vitejs/vite',
        language: 'TypeScript',
        license: 'MIT',
        text: '# Vite',
      }),
    ].join('\n');

    const wikiLines = [
      JSON.stringify({
        id: 'wiki-1',
        source: 'wikipedia',
        title: 'Operating System',
        url: 'https://en.wikipedia.org/wiki/Operating_system',
        text: 'An OS manages hardware.',
      }),
    ].join('\n');

    await fs.writeFile(path.join(testInputDir, 'github.jsonl'), ghLines, 'utf-8');
    await fs.writeFile(path.join(testInputDir, 'wikipedia.jsonl'), wikiLines, 'utf-8');

    const builder = new CorpusBuilder({
      validatedInputDir: testInputDir,
      outputCorpusPath: testOutputPath,
    });

    const logs: string[] = [];
    const result = await builder.buildCorpus(testInputDir, testOutputPath, (msg) => logs.push(msg));

    expect(result.totalRecordsRead).toBe(2);
    expect(result.totalDocumentsConverted).toBe(2);
    expect(result.totalRecordsSkipped).toBe(0);

    const exists = await fs.stat(testOutputPath).then(() => true).catch(() => false);
    expect(exists).toBe(true);

    const content = await fs.readFile(testOutputPath, 'utf-8');
    const lines = content.trim().split('\n');
    expect(lines).toHaveLength(2);

    const doc1 = JSON.parse(lines[0]);
    const doc2 = JSON.parse(lines[1]);

    expect(['github', 'wikipedia']).toContain(doc1.plugin);
    expect(['github', 'wikipedia']).toContain(doc2.plugin);
  });
});
