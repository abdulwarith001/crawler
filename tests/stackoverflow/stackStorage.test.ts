import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { StackStorage } from '../../src/plugins/stackoverflow/storage/stackStorage.js';
import { StackConfigLoader } from '../../src/plugins/stackoverflow/config/stackConfigLoader.js';

describe('StackStorage Subsystem', () => {
  const testOutputDir = 'output/test_stackoverflow';
  const configLoader = new StackConfigLoader();
  const config = configLoader.load({
    tags: ['reactjs'],
    outputDir: testOutputDir,
  });

  const storage = new StackStorage(config);

  beforeEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should generate correct file paths for tags', () => {
    expect(storage.getFilePath('reactjs')).toBe(path.join(testOutputDir, 'reactjs.json'));
    expect(storage.getFilePath('node.js')).toBe(path.join(testOutputDir, 'node.js.json'));
  });

  it('should save and load a RawTagDataset dataset correctly', async () => {
    const datasetData = {
      tag: 'reactjs',
      totalQuestions: 1,
      collectedAt: new Date().toISOString(),
      questions: [
        {
          question_id: 101,
          title: 'How to use hooks in React?',
          body: '<p>Explain useState</p>',
          tags: ['reactjs'],
          score: 25,
          view_count: 500,
          is_answered: true,
          creation_date: 1600000000,
          answers: [],
          comments: [],
          link: 'https://stackoverflow.com/questions/101/how-to-use-hooks-in-react',
        },
      ],
    };

    const savedPath = await storage.saveDataset(datasetData);
    expect(savedPath).toBe(path.join(testOutputDir, 'reactjs.json'));

    const loaded = await storage.loadDataset('reactjs');
    expect(loaded).not.toBeNull();
    expect(loaded?.tag).toBe('reactjs');
    expect(loaded?.totalQuestions).toBe(1);
    expect(loaded?.questions[0].title).toBe('How to use hooks in React?');
  });
});
