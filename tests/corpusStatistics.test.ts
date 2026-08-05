import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { CorpusStatistics } from '../src/corpus/corpusStatistics.js';

describe('CorpusStatistics', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'corpus_stats_tmp');
  const corpusFile = path.join(tmpDir, 'training_corpus.txt');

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

  it('should track text metrics and save stats JSON report', async () => {
    await fs.mkdir(tmpDir, { recursive: true });
    await fs.writeFile(corpusFile, 'Sample content inside corpus file', 'utf-8');

    const stats = new CorpusStatistics();
    stats.recordDocument('Title: Test Document\n\nContent:\nSample content inside corpus file');
    stats.recordSkipped();

    const report = await stats.generateReport(corpusFile);

    expect(report.documentsProcessed).toBe(1);
    expect(report.skippedDocuments).toBe(1);
    expect(report.wordsWritten).toBeGreaterThan(5);
    expect(report.estimatedTokens).toBeGreaterThan(5);

    const statsJsonFile = path.join(tmpDir, 'training_corpus.stats.json');
    const savedContent = await fs.readFile(statsJsonFile, 'utf-8');
    const parsed = JSON.parse(savedContent);

    expect(parsed.documentsProcessed).toBe(1);
  });
});
