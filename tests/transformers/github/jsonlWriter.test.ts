import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { JSONLWriter } from '../../../src/transformers/github/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/github/config/transformerConfigLoader.js';

describe('JSONLWriter Subsystem', () => {
  const testInputDir = 'output/test_github_extracted_input';
  const testOutputDir = 'output/test_github_transformed_output';

  const configLoader = new TransformerConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const writer = new JSONLWriter(config);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should list and read extracted GitHub JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'abdulwarith001_nova.json'),
      JSON.stringify({ repository: 'abdulwarith001/nova' }),
      'utf-8'
    );

    const list = await writer.listExtractedDatasets();
    expect(list).toEqual(['abdulwarith001_nova.json']);

    const content = await writer.readExtractedDataset('abdulwarith001_nova.json');
    expect(content?.repository).toBe('abdulwarith001/nova');
  });

  it('should write TransformedDocument object as a valid JSONL line', async () => {
    const docData = {
      id: 'github-abdulwarith001-nova',
      source: 'github' as const,
      repository: 'abdulwarith001/nova',
      language: 'TypeScript',
      license: 'MIT',
      text: 'Repository:\nabdulwarith001/nova',
      metadata: {
        transformedAt: new Date().toISOString(),
        totalFilesIncluded: 10,
        totalLines: 50,
        estimatedTokens: 200,
      },
    };

    const writtenPath = await writer.writeDocumentJSONL(docData);
    expect(writtenPath).toBe(path.join(testOutputDir, 'abdulwarith001_nova.jsonl'));

    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsedLine = JSON.parse(content.trim());
    expect(parsedLine.id).toBe('github-abdulwarith001-nova');
    expect(parsedLine.source).toBe('github');
  });
});
