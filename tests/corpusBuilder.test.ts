import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { CorpusBuilder } from '../src/corpus/corpusBuilder.js';

describe('CorpusBuilder Pipeline', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'corpus_builder_tmp');
  const dataset1 = path.join(tmpDir, 'react.cleaned.json');
  const dataset2 = path.join(tmpDir, 'mdn.cleaned.json');
  const corpusOutput = path.join(tmpDir, 'training_corpus.txt');

  beforeEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  afterEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should concatenate multiple datasets into a clean natural language training corpus', async () => {
    await fs.mkdir(tmpDir, { recursive: true });

    const records1 = [
      {
        title: 'React useEffect Hook',
        tags: ['react', 'hooks'],
        content: 'The useEffect Hook allows you to synchronize function components with external systems.',
      },
    ];

    const records2 = [
      {
        title: 'Proxy Constructor',
        tags: ['javascript', 'proxy'],
        content: 'The Proxy constructor creates Proxy objects that wrap another object and intercept operations.',
      },
    ];

    await fs.writeFile(dataset1, JSON.stringify(records1), 'utf-8');
    await fs.writeFile(dataset2, JSON.stringify(records2), 'utf-8');

    const builder = new CorpusBuilder();
    const report = await builder.buildCorpus([dataset1, dataset2], corpusOutput);

    expect(report.documentsProcessed).toBe(2);
    expect(report.skippedDocuments).toBe(0);

    const corpusText = await fs.readFile(corpusOutput, 'utf-8');

    expect(corpusText).toContain('Title: React useEffect Hook');
    expect(corpusText).toContain('Title: Proxy Constructor');
    expect(corpusText).toContain('==================================================');

    const statsFile = path.join(tmpDir, 'training_corpus.stats.json');
    const statsJson = JSON.parse(await fs.readFile(statsFile, 'utf-8'));
    expect(statsJson.documentsProcessed).toBe(2);
  });
});
