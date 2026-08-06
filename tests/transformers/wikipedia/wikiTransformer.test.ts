import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiTransformer } from '../../../src/transformers/wikipedia/wikiTransformer.js';
import { JSONLWriter } from '../../../src/transformers/wikipedia/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/wikipedia/config/transformerConfigLoader.js';

describe('WikiTransformer Master Orchestrator', () => {
  const testInputDir = 'output/test_wiki_transformer_input';
  const testOutputDir = 'output/test_wiki_transformer_output';

  const configLoader = new TransformerConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const writer = new JSONLWriter(config);
  const transformer = new WikiTransformer(undefined, writer);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should transform extracted Wikipedia JSON records into valid TransformedWikiDoc JSONL datasets', async () => {
    const rawData = {
      title: 'Operating System',
      url: 'https://en.wikipedia.org/wiki/Operating_system',
      summary: 'An OS manages hardware resources.',
      sections: [
        {
          heading: 'History',
          content: 'Early computers did not have an OS.',
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'operating_system.json'),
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
    expect(docs[0].title).toBe('Operating System');
    expect(docs[0].source).toBe('wikipedia');
    expect(docs[0].metadata.totalSectionsIncluded).toBe(1);

    const writtenPath = path.join(testOutputDir, 'operating_system.jsonl');
    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsed = JSON.parse(content.trim());
    expect(parsed.title).toBe('Operating System');
  });
});
