import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DatasetSplitter } from '../../src/splitter/datasetSplitter.js';

describe('Stratified DatasetSplitter Tests', () => {
  const testDir = path.join(process.cwd(), 'tmp_test_splitter');
  const inputDir = path.join(testDir, 'selected');
  const outputDir = path.join(testDir, 'split');

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
    await fs.mkdir(inputDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('should split each source independently into train, validation, and test partitions', async () => {
    // Source 1: Stack Overflow (100 docs)
    const soDocs = Array.from({ length: 100 }, (_, i) => ({
      id: `so-${i}`,
      source: 'stackoverflow',
      text: `stackoverflow question ${i}`,
      metadata: { estimatedTokens: 50 },
    }));
    await fs.writeFile(
      path.join(inputDir, 'stackoverflow.jsonl'),
      soDocs.map((d) => JSON.stringify(d)).join('\n') + '\n',
      'utf-8'
    );

    // Source 2: Competitive Programming (50 docs)
    const cpDocs = Array.from({ length: 50 }, (_, i) => ({
      id: `cp-${i}`,
      source: 'cp',
      text: `competitive programming problem ${i}`,
      metadata: { estimatedTokens: 100 },
    }));
    await fs.writeFile(
      path.join(inputDir, 'cp.jsonl'),
      cpDocs.map((d) => JSON.stringify(d)).join('\n') + '\n',
      'utf-8'
    );

    const splitter = new DatasetSplitter();
    const { manifest, report } = await splitter.splitCorpus({
      inputDir,
      outputDir,
      trainRatio: 0.90,
      validationRatio: 0.05,
      testRatio: 0.05,
      seed: 42,
    });

    expect(manifest.totalDocumentCount).toBe(150);
    expect(manifest.trainCount).toBe(90 + 45); // 135
    expect(manifest.validationCount).toBe(5 + 2); // 7
    expect(manifest.testCount).toBe(5 + 3); // 8

    expect(manifest.sources).toBeDefined();
    expect(manifest.sources!['stackoverflow'].trainDocuments).toBe(90);
    expect(manifest.sources!['stackoverflow'].validationDocuments).toBe(5);
    expect(manifest.sources!['stackoverflow'].testDocuments).toBe(5);

    expect(manifest.sources!['cp'].trainDocuments).toBe(45);
    expect(manifest.sources!['cp'].validationDocuments).toBe(2);
    expect(manifest.sources!['cp'].testDocuments).toBe(3);

    // Verify actual files written
    const trainSO = (await fs.readFile(path.join(outputDir, 'train', 'stackoverflow.jsonl'), 'utf-8')).trim().split('\n');
    const valSO = (await fs.readFile(path.join(outputDir, 'validation', 'stackoverflow.jsonl'), 'utf-8')).trim().split('\n');
    const testSO = (await fs.readFile(path.join(outputDir, 'test', 'stackoverflow.jsonl'), 'utf-8')).trim().split('\n');

    expect(trainSO.length).toBe(90);
    expect(valSO.length).toBe(5);
    expect(testSO.length).toBe(5);
  });
});
