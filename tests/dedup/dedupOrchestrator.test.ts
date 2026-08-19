import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DedupOrchestrator } from '../../src/dedup/dedupOrchestrator.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('DedupOrchestrator Master Orchestrator Integration Tests', () => {
  const tmpDir = 'output/test_dedup_orchestrator';
  const inputCorpusPath = path.join(tmpDir, 'corpus.jsonl');
  const outputDedupPath = path.join(tmpDir, 'deduplicated.jsonl');
  const outputReportPath = path.join(tmpDir, 'duplicates_removed.json');

  beforeEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
    await fs.mkdir(tmpDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('should run multi-stage deduplication, remove exact/near duplicates, and save output JSONL and JSON audit report', async () => {
    const doc1: CorpusDocument = {
      id: 'doc-1',
      source: 'github',
      plugin: 'github',
      title: 'Original Document',
      text: 'This is an original unique document for testing deduplication engine.',
      metadata: { key: 'val1' },
    };

    const doc2Exact: CorpusDocument = {
      id: 'doc-2-exact',
      source: 'reddit',
      plugin: 'reddit',
      title: 'Exact Copy',
      text: 'This is an original unique document for testing deduplication engine.',
      metadata: { key: 'val2' },
    };

    const doc3SimHash: CorpusDocument = {
      id: 'doc-3-simhash',
      source: 'github',
      plugin: 'github',
      title: 'Near Duplicate',
      text: 'This is an original unique document for testing deduplication process.',
      metadata: { key: 'val3' },
    };

    const doc4Unique: CorpusDocument = {
      id: 'doc-4-unique',
      source: 'books',
      plugin: 'books',
      title: 'Completely Unique',
      text: 'Quantum computing utilizes qubits to perform complex matrix calculations in parallel.',
      metadata: { key: 'val4' },
    };

    const corpusLines = [
      JSON.stringify(doc1),
      JSON.stringify(doc2Exact),
      JSON.stringify(doc3SimHash),
      JSON.stringify(doc4Unique),
    ].join('\n');

    await fs.writeFile(inputCorpusPath, corpusLines, 'utf-8');

    const orchestrator = new DedupOrchestrator({
      corpusInputPath: inputCorpusPath,
      deduplicatedOutputPath: outputDedupPath,
      reportOutputPath: outputReportPath,
      simHashMaxHammingDistance: 6,
    });

    const logs: string[] = [];
    const report = await orchestrator.runDeduplication(
      inputCorpusPath,
      outputDedupPath,
      outputReportPath,
      (msg) => logs.push(msg)
    );

    expect(report.documentsProcessed).toBe(4);
    expect(report.uniqueDocuments).toBe(2);
    expect(report.exactDuplicates).toBe(1);
    expect(report.nearDuplicates).toBe(1);
    expect(report.removalPercentage).toBe(50);

    const githubContent = await fs.readFile(path.join(tmpDir, 'github.jsonl'), 'utf-8');
    expect(githubContent.trim().split('\n')).toHaveLength(1);

    const booksContent = await fs.readFile(path.join(tmpDir, 'books.jsonl'), 'utf-8');
    expect(booksContent.trim().split('\n')).toHaveLength(1);

    const reportContent = JSON.parse(await fs.readFile(outputReportPath, 'utf-8'));
    expect(reportContent.uniqueDocuments).toBe(2);
    expect(reportContent.removalPercentage).toBe(50);
  });
});
