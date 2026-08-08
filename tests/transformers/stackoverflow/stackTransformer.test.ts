import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { StackTransformer } from '../../../src/transformers/stackoverflow/stackTransformer.js';
import { JSONLWriter } from '../../../src/transformers/stackoverflow/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/stackoverflow/config/transformerConfigLoader.js';

describe('StackTransformer Master Orchestrator', () => {
  const testInputDir = 'output/test_stack_transformer_input';
  const testOutputDir = 'output/test_stack_transformer_output';

  const configLoader = new TransformerConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const writer = new JSONLWriter(config);
  const transformer = new StackTransformer(undefined, writer);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should transform extracted Stack Overflow JSON records into valid TransformedStackDoc JSONL datasets', async () => {
    const rawData = {
      question_id: 1049800,
      title: 'How do I debounce a function in JavaScript?',
      tags: ['javascript', 'debounce'],
      body: 'I need to limit call rates.',
      answers: [
        {
          id: 1,
          score: 50,
          is_accepted: true,
          body: 'Use setTimeout wrapper.',
        },
      ],
      codeBlocks: [
        {
          language: 'js',
          code: 'function debounce() {}',
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, '1049800.json'),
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

    expect(docs.length).toBe(1);
    expect(docs[0].title).toBe('How do I debounce a function in JavaScript?');
    expect(docs[0].source).toBe('stackoverflow');
    expect(docs[0].metadata.totalAnswersIncluded).toBe(1);

    const writtenPath = path.join(testOutputDir, 'stackoverflow', '1049800.jsonl');
    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsed = JSON.parse(content.trim());
    expect(parsed.questionId).toBe(1049800);
  });
});
