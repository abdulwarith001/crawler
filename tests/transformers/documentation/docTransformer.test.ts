import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocTransformer } from '../../../src/transformers/documentation/docTransformer.js';
import { JSONLWriter } from '../../../src/transformers/documentation/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/documentation/config/transformerConfigLoader.js';

describe('DocTransformer Master Orchestrator', () => {
  const testInputDir = 'output/test_doc_transformer_input';
  const testOutputDir = 'output/test_doc_transformer_output';

  const configLoader = new TransformerConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const writer = new JSONLWriter(config);
  const transformer = new DocTransformer(undefined, writer);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should transform extracted documentation JSON records into valid TransformedDocDoc JSONL datasets', async () => {
    const rawData = {
      title: 'app.use()',
      source: 'Express Documentation',
      url: 'https://expressjs.com/api.html#app.use',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'app.use([path,] callback [, callback...])',
        },
        {
          type: 'paragraph',
          text: 'Mounts the specified middleware function.',
        },
        {
          type: 'example',
          code: 'app.use(express.json());',
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'express_app_use.json'),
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
    expect(docs[0].title).toBe('app.use()');
    expect(docs[0].source).toBe('documentation');
    expect(docs[0].metadata.totalSectionsIncluded).toBe(3);

    const writtenPath = path.join(testOutputDir, 'documentation', 'express_app_use.jsonl');
    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsed = JSON.parse(content.trim());
    expect(parsed.title).toBe('app.use()');
  });
});
