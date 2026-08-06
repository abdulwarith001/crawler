import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { JSONLWriter } from '../../../src/transformers/stackoverflow/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/stackoverflow/config/transformerConfigLoader.js';

describe('JSONLWriter Subsystem', () => {
  const testInputDir = 'output/test_stack_extracted_input';
  const testOutputDir = 'output/test_stack_transformed_output';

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

  it('should list and read extracted Stack Overflow JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, '1049800.json'),
      JSON.stringify({ question_id: 1049800, title: 'How do I debounce?' }),
      'utf-8'
    );

    const list = await writer.listExtractedDatasets();
    expect(list).toEqual(['1049800.json']);

    const content = await writer.readExtractedDataset('1049800.json');
    expect(content?.question_id).toBe(1049800);
  });

  it('should write TransformedStackDoc object as a valid JSONL line', async () => {
    const docData = {
      id: 'stack-1049800',
      source: 'stackoverflow' as const,
      questionId: 1049800,
      title: 'How do I debounce a function in JavaScript?',
      tags: ['javascript', 'debounce'],
      text: 'Question:\nHow do I debounce?',
      metadata: {
        transformedAt: new Date().toISOString(),
        totalAnswersIncluded: 1,
        totalCodeBlocksIncluded: 1,
        totalLines: 15,
        estimatedTokens: 80,
      },
    };

    const writtenPath = await writer.writeDocumentJSONL(docData);
    expect(writtenPath).toBe(path.join(testOutputDir, '1049800.jsonl'));

    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsedLine = JSON.parse(content.trim());
    expect(parsedLine.id).toBe('stack-1049800');
    expect(parsedLine.source).toBe('stackoverflow');
  });
});
