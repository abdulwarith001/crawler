import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { DatasetSplitter } from '../../src/splitter/datasetSplitter.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('DatasetSplitter Master Orchestrator', () => {
  let tmpDir: string;
  let corpusPath: string;
  let outputDir: string;
  let splitter: DatasetSplitter;

  const sampleDocs: CorpusDocument[] = Array.from({ length: 100 }, (_, i) => ({
    id: `doc-${i}`,
    source: 'github',
    title: `Document ${i}`,
    language: 'TypeScript',
    text: `Content for document ${i}. Python is language ${i}.`,
    metadata: {
      index: i,
    },
  }));

  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'splitter-test-'));
    corpusPath = path.join(tmpDir, 'corpus.jsonl');
    outputDir = path.join(tmpDir, 'datasets');
    splitter = new DatasetSplitter();

    const corpusLines = sampleDocs.map((d) => JSON.stringify(d)).join('\n') + '\n';
    await fs.writeFile(corpusPath, corpusLines, 'utf-8');

    // Create manifest.json
    await fs.writeFile(
      path.join(tmpDir, 'manifest.json'),
      JSON.stringify({ version: '1.0.0', sha256: 'mock-corpus-sha256-hash' }),
      'utf-8'
    );
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('should compute split counts correctly', () => {
    const counts = splitter.split(100, { train: 0.9, validation: 0.05, test: 0.05 });
    expect(counts.trainCount).toBe(90);
    expect(counts.validationCount).toBe(5);
    expect(counts.testCount).toBe(5);
    expect(counts.trainCount + counts.validationCount + counts.testCount).toBe(100);
  });

  it('should split corpus into 90% train, 5% val, 5% test streaming datasets', async () => {
    const { manifest, report } = await splitter.splitCorpus({
      inputPath: corpusPath,
      outputDir,
      trainRatio: 0.9,
      validationRatio: 0.05,
      testRatio: 0.05,
      seed: 42,
      shuffle: true,
    });

    expect(manifest.totalDocumentCount).toBe(100);
    expect(manifest.trainCount).toBe(90);
    expect(manifest.validationCount).toBe(5);
    expect(manifest.testCount).toBe(5);

    expect(report.documentsProcessed).toBe(100);
    expect(report.trainDocuments).toBe(90);

    // Verify train.jsonl
    const trainLines = (await fs.readFile(path.join(outputDir, 'jsonl', 'train.jsonl'), 'utf-8')).trim().split('\n');
    expect(trainLines.length).toBe(90);

    // Verify train.txt document separator <|endofdoc|>
    const trainTxt = await fs.readFile(path.join(outputDir, 'txt', 'train.txt'), 'utf-8');
    const endOfDocMatches = trainTxt.match(/<\|endofdoc\|>/g);
    expect(endOfDocMatches?.length).toBe(90);
  });

  it('should guarantee 100% deterministic reproducibility with the same random seed', async () => {
    const outputDir1 = path.join(tmpDir, 'datasets1');
    const outputDir2 = path.join(tmpDir, 'datasets2');

    await splitter.splitCorpus({
      inputPath: corpusPath,
      outputDir: outputDir1,
      seed: 42,
    });

    await splitter.splitCorpus({
      inputPath: corpusPath,
      outputDir: outputDir2,
      seed: 42,
    });

    const train1 = await fs.readFile(path.join(outputDir1, 'jsonl', 'train.jsonl'), 'utf-8');
    const train2 = await fs.readFile(path.join(outputDir2, 'jsonl', 'train.jsonl'), 'utf-8');

    expect(train1).toBe(train2);

    const txt1 = await fs.readFile(path.join(outputDir1, 'txt', 'train.txt'), 'utf-8');
    const txt2 = await fs.readFile(path.join(outputDir2, 'txt', 'train.txt'), 'utf-8');

    expect(txt1).toBe(txt2);
  });

  it('should support writeJSONL and writeTXT standalone API methods', async () => {
    const jsonlPath = path.join(tmpDir, 'custom.jsonl');
    const txtPath = path.join(tmpDir, 'custom.txt');

    await splitter.writeJSONL(sampleDocs.slice(0, 3), jsonlPath);
    await splitter.writeTXT(sampleDocs.slice(0, 3), txtPath);

    const jsonlContent = await fs.readFile(jsonlPath, 'utf-8');
    expect(jsonlContent.trim().split('\n').length).toBe(3);

    const txtContent = await fs.readFile(txtPath, 'utf-8');
    expect(txtContent).toContain('<|endofdoc|>');
  });
});
