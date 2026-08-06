import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubExtractor } from '../../../src/extractors/github/githubExtractor.js';
import { GitHubExtractorStorage } from '../../../src/extractors/github/storage/githubExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/github/config/extractorConfigLoader.js';

describe('GitHubExtractor Master Orchestrator', () => {
  const testInputDir = 'output/test_github_extractor_input';
  const testOutputDir = 'output/test_github_extractor_output';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new GitHubExtractorStorage(config);
  const extractor = new GitHubExtractor(storage);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should read raw dataset, classify files/repo, calculate statistics, and export normalized JSON', async () => {
    const rawRepo = {
      owner: 'facebook',
      repo: 'react',
      url: 'https://github.com/facebook/react',
      files: [
        {
          path: 'src/index.ts',
          content: 'import React from "react";',
        },
        {
          path: 'tests/index.test.ts',
          content: 'test("hello", () => {});',
        },
        {
          path: 'tsconfig.json',
          content: '{}',
        },
        {
          path: 'README.md',
          content: '# React',
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'facebook_react.json'),
      JSON.stringify(rawRepo, null, 2),
      'utf-8'
    );

    const logs: string[] = [];
    const datasets = await extractor.extract(
      {
        inputDir: testInputDir,
        outputDir: testOutputDir,
      },
      (msg) => logs.push(msg)
    );

    expect(datasets.length).toBe(1);
    expect(datasets[0].repository.name).toBe('facebook/react');
    expect(datasets[0].statistics.totalFiles).toBe(4);
    expect(datasets[0].statistics.sourceFiles).toBe(1);
    expect(datasets[0].statistics.testFiles).toBe(1);
    expect(datasets[0].statistics.configFiles).toBe(1);
    expect(datasets[0].statistics.docFiles).toBe(1);

    const fullLog = logs.join('\n');
    expect(fullLog).toContain('Loading repository...');
    expect(fullLog).toContain('Detected:');
    expect(fullLog).toContain('Languages:\nJSON\nMarkdown\nTypeScript');
    expect(fullLog).toContain('Source Files:\n1');
    expect(fullLog).toContain('Tests:\n1');
    expect(fullLog).toContain('Configs:\n1');
    expect(fullLog).toContain('Documentation:\n1');
    expect(fullLog).toContain('Saved extracted repository.');
  });
});
