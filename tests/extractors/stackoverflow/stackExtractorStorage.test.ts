import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { StackExtractorStorage } from '../../../src/extractors/stackoverflow/storage/stackExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/stackoverflow/config/extractorConfigLoader.js';

describe('StackExtractorStorage Subsystem', () => {
  const testInputDir = 'output/test_so_raw_storage';
  const testOutputDir = 'output/test_so_extracted_storage';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new StackExtractorStorage(config);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should list and read raw Stack Overflow JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'reactjs.json'),
      JSON.stringify({ items: [{ question_id: 100 }] }),
      'utf-8'
    );

    const list = await storage.listRawDatasets();
    expect(list).toEqual(['reactjs.json']);

    const content = await storage.readRawDataset('reactjs.json');
    expect(content?.items[0].question_id).toBe(100);
  });

  it('should save and validate ExtractedStackDataset payload', async () => {
    const datasetData = {
      question: {
        id: 999,
        title: 'Test Q',
        body: '<p>Test</p>',
        score: 10,
        views: 100,
        tags: ['js'],
        createdAt: new Date().toISOString(),
        detectedLanguage: 'JavaScript',
        questionType: 'how-to' as const,
        difficulty: 'beginner' as const,
      },
      acceptedAnswer: null,
      answers: [],
      comments: [],
      codeBlocks: [],
      metadata: {
        extractedAt: new Date().toISOString(),
        totalAnswers: 0,
        totalComments: 0,
        totalCodeBlocks: 0,
      },
    };

    const savedPath = await storage.saveExtractedDataset(datasetData);
    expect(savedPath).toBe(path.join(testOutputDir, '999.json'));
  });
});
