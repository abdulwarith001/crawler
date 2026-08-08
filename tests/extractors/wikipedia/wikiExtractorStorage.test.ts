import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiExtractorStorage } from '../../../src/extractors/wikipedia/storage/wikiExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/wikipedia/config/extractorConfigLoader.js';

describe('WikiExtractorStorage Subsystem', () => {
  const testInputDir = 'output/test_wiki_raw_storage';
  const testOutputDir = 'output/test_wiki_extracted_storage';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new WikiExtractorStorage(config);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should list and read raw Wikipedia JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'typescript.json'),
      JSON.stringify({ title: 'TypeScript', html: '<p>Test</p>' }),
      'utf-8'
    );

    const list = await storage.listRawDatasets();
    expect(list).toEqual(['typescript.json']);

    const content = await storage.readRawDataset('typescript.json');
    expect(content?.title).toBe('TypeScript');
  });

  it('should save and validate ExtractedWikiDataset payload', async () => {
    const datasetData = {
      article: {
        pageId: 1,
        title: 'TypeScript (programming language)',
        url: 'https://en.wikipedia.org/wiki/TypeScript',
        language: 'en',
      },
      summary: {
        text: 'Summary text',
        html: '<p>Summary text</p>',
      },
      sections: [],
      tables: [],
      references: [],
      categories: ['TypeScript'],
      metadata: {
        extractedAt: new Date().toISOString(),
        totalSections: 0,
        totalTables: 0,
        totalReferences: 0,
        totalCategories: 1,
      },
    };

    const savedPath = await storage.saveExtractedDataset(datasetData, 'typescript_programming_language');
    expect(savedPath).toBe(path.join(testOutputDir, 'typescript_programming_language.jsonl'));
  });
});
