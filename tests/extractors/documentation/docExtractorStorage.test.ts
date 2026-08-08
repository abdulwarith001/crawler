import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocExtractorStorage } from '../../../src/extractors/documentation/storage/docExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/documentation/config/extractorConfigLoader.js';

describe('DocExtractorStorage Subsystem', () => {
  const testInputDir = 'output/test_doc_raw_storage';
  const testOutputDir = 'output/test_doc_extracted_storage';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new DocExtractorStorage(config);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should list and read raw documentation JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'nextjs_docs.json'),
      JSON.stringify({ title: 'Next.js Docs' }),
      'utf-8'
    );

    const list = await storage.listRawDatasets();
    expect(list).toEqual(['nextjs_docs.json']);

    const content = await storage.readRawDataset('nextjs_docs.json');
    expect(content?.title).toBe('Next.js Docs');
  });

  it('should save and validate ExtractedDocDataset payload', async () => {
    const datasetData = {
      page: {
        url: 'https://nextjs.org/docs',
        title: 'Getting Started',
        language: 'en',
      },
      sections: [],
      codeBlocks: [],
      tables: [],
      links: [],
      metadata: {
        extractedAt: new Date().toISOString(),
        totalSections: 0,
        totalCodeBlocks: 0,
        totalTables: 0,
        totalLinks: 0,
      },
    };

    const savedPath = await storage.saveExtractedDataset(datasetData, 'nextjs_getting_started');
    expect(savedPath).toBe(path.join(testOutputDir, 'nextjs_getting_started.jsonl'));
  });
});
