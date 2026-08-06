import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DedupReader } from '../../src/dedup/storage/dedupReader.js';
import { DedupWriter } from '../../src/dedup/storage/dedupWriter.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';
import { DedupReport } from '../../src/dedup/types/index.js';

describe('Deduplication Storage Subsystem (Reader & Writer)', () => {
  const tmpDir = 'output/test_dedup_storage';
  const testCorpusPath = path.join(tmpDir, 'corpus.jsonl');
  const testOutputPath = path.join(tmpDir, 'deduplicated.jsonl');
  const testReportPath = path.join(tmpDir, 'duplicates_removed.json');

  beforeEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
    await fs.mkdir(tmpDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('should stream corpus documents asynchronously using DedupReader', async () => {
    const doc1: CorpusDocument = { id: 'd1', source: 's1', plugin: 'p1', text: 'Text 1', metadata: {} };
    const doc2: CorpusDocument = { id: 'd2', source: 's2', plugin: 'p2', text: 'Text 2', metadata: {} };

    await fs.writeFile(testCorpusPath, `${JSON.stringify(doc1)}\n${JSON.stringify(doc2)}\n`, 'utf-8');

    const reader = new DedupReader();
    const readDocs: CorpusDocument[] = [];

    for await (const doc of reader.streamCorpus(testCorpusPath)) {
      readDocs.push(doc);
    }

    expect(readDocs).toHaveLength(2);
    expect(readDocs[0].id).toBe('d1');
    expect(readDocs[1].id).toBe('d2');
  });

  it('should write deduplicated JSONL records and audit report metrics using DedupWriter', async () => {
    const writer = new DedupWriter();
    await writer.initOutputFile(testOutputPath);

    const doc: CorpusDocument = { id: 'clean-1', source: 's', plugin: 'p', text: 'Clean text', metadata: {} };
    await writer.writeDocuments([doc], testOutputPath);

    const report: DedupReport = {
      documentsProcessed: 10,
      exactDuplicates: 2,
      nearDuplicates: 1,
      uniqueDocuments: 7,
      removalPercentage: 30,
      perStrategyBreakdown: { ExactHashStrategy: 2, SimHashStrategy: 1 },
      durationMs: 45,
    };

    await writer.writeReport(report, testReportPath);

    const outputContent = await fs.readFile(testOutputPath, 'utf-8');
    expect(outputContent).toContain('clean-1');

    const reportContent = await fs.readFile(testReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);
    expect(parsedReport.removalPercentage).toBe(30);
    expect(parsedReport.uniqueDocuments).toBe(7);
  });
});
