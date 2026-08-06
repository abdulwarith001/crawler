import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubTransformer } from '../../../src/transformers/github/githubTransformer.js';
import { JSONLWriter } from '../../../src/transformers/github/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/github/config/transformerConfigLoader.js';

describe('GitHubTransformer Master Orchestrator', () => {
  const testInputDir = 'output/test_github_transformer_input';
  const testOutputDir = 'output/test_github_transformer_output';

  const configLoader = new TransformerConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const writer = new JSONLWriter(config);
  const transformer = new GitHubTransformer(undefined, writer);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should transform extracted GitHub JSON records into valid TransformedDocument JSONL datasets', async () => {
    const rawData = {
      repository: 'vitejs/vite',
      description: 'Next Generation Frontend Tooling',
      language: 'TypeScript',
      license: 'MIT',
      readme: '# Vite\nFrontend tool.',
      files: [
        {
          path: 'src/node/index.ts',
          category: 'source',
          language: 'TypeScript',
          code: 'export function createServer() {}',
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'vitejs_vite.json'),
      JSON.stringify(rawData, null, 2),
      'utf-8'
    );

    const logs: string[] = [];
    const docs = await transformer.transform(
      {
        inputDir: testInputDir,
        outputDir: testOutputDir,
      },
      (msg) => logs.push(msg)
    );

    expect(docs.length).toBeGreaterThanOrEqual(1);
    expect(docs[0].repository).toBe('vitejs/vite');
    expect(docs[0].source).toBe('github');

    const writtenPath = path.join(testOutputDir, 'vitejs_vite.jsonl');
    const content = await fs.readFile(writtenPath, 'utf-8');
    const firstLine = content.trim().split('\n')[0];
    const parsed = JSON.parse(firstLine);
    expect(parsed.repository).toBe('vitejs/vite');
  });
});
