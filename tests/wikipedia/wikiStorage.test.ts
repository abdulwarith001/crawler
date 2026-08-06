import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiStorage } from '../../src/plugins/wikipedia/storage/wikiStorage.js';
import { WikiConfigLoader } from '../../src/plugins/wikipedia/config/wikiConfigLoader.js';

describe('WikiStorage Subsystem', () => {
  const testOutputDir = 'output/test_wikipedia_storage';
  const configLoader = new WikiConfigLoader();
  const config = configLoader.load({
    seeds: ['Artificial intelligence'],
    outputDir: testOutputDir,
  });

  const storage = new WikiStorage(config);

  beforeEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should generate correct sanitized file paths for seed topics', () => {
    expect(storage.getFilePath('Artificial intelligence')).toBe(
      path.join(testOutputDir, 'artificial_intelligence.json')
    );
    expect(storage.getFilePath('Transformer (deep learning)')).toBe(
      path.join(testOutputDir, 'transformer_deep_learning_.json')
    );
  });

  it('should save and load a RawWikiDataset dataset correctly', async () => {
    const datasetData = {
      seed: 'Artificial intelligence',
      seedUrl: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      totalArticles: 1,
      collectedAt: new Date().toISOString(),
      articles: [
        {
          url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
          title: 'Artificial intelligence',
          depth: 0,
          html: '<html><body><p>AI content</p></body></html>',
          categories: ['Computer science'],
          references: [],
          links: [],
          collectedAt: new Date().toISOString(),
        },
      ],
    };

    const savedPath = await storage.saveDataset(datasetData);
    expect(savedPath).toBe(path.join(testOutputDir, 'artificial_intelligence.json'));

    const loaded = await storage.loadDataset('Artificial intelligence');
    expect(loaded).not.toBeNull();
    expect(loaded?.seed).toBe('Artificial intelligence');
    expect(loaded?.totalArticles).toBe(1);
    expect(loaded?.articles[0].title).toBe('Artificial intelligence');
  });
});
