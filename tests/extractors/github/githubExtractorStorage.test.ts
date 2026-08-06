import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubExtractorStorage } from '../../../src/extractors/github/storage/githubExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/github/config/extractorConfigLoader.js';

describe('GitHubExtractorStorage Subsystem', () => {
  const testInputDir = 'output/test_github_raw_storage';
  const testOutputDir = 'output/test_github_extracted_storage';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new GitHubExtractorStorage(config);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should list and read raw repository JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'facebook_react.json'),
      JSON.stringify({ repo: 'react' }),
      'utf-8'
    );

    const list = await storage.listRawDatasets();
    expect(list).toEqual(['facebook_react.json']);

    const content = await storage.readRawDataset('facebook_react.json');
    expect(content?.repo).toBe('react');
  });

  it('should save and validate ExtractedRepoDataset payload', async () => {
    const datasetData = {
      repository: {
        name: 'facebook/react',
        owner: 'facebook',
        repo: 'react',
        url: 'https://github.com/facebook/react',
        primaryLanguage: 'TypeScript',
        languages: ['TypeScript'],
        license: 'MIT',
        projectType: 'library',
      },
      statistics: {
        totalFiles: 1,
        sourceFiles: 1,
        testFiles: 0,
        configFiles: 0,
        docFiles: 0,
        exampleFiles: 0,
        scriptFiles: 0,
        assetFiles: 0,
        generatedFiles: 0,
        binaryFiles: 0,
        unknownFiles: 0,
        totalSizeBytes: 100,
      },
      files: [
        {
          path: 'src/index.ts',
          language: 'TypeScript',
          extension: '.ts',
          type: 'source' as const,
          size: 100,
          content: 'export const a = 1;',
        },
      ],
      extractedAt: new Date().toISOString(),
    };

    const savedPath = await storage.saveExtractedDataset(datasetData);
    expect(savedPath).toBe(path.join(testOutputDir, 'facebook_react.json'));
  });
});
