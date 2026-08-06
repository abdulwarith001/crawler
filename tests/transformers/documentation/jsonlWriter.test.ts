import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { JSONLWriter } from '../../../src/transformers/documentation/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/documentation/config/transformerConfigLoader.js';

describe('JSONLWriter Subsystem', () => {
  const testInputDir = 'output/test_doc_extracted_input';
  const testOutputDir = 'output/test_doc_transformed_output';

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

  it('should list and read extracted documentation JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'express_app_use.json'),
      JSON.stringify({ title: 'app.use()' }),
      'utf-8'
    );

    const list = await writer.listExtractedDatasets();
    expect(list).toEqual(['express_app_use.json']);

    const content = await writer.readExtractedDataset('express_app_use.json');
    expect(content?.title).toBe('app.use()');
  });

  it('should write TransformedDocDoc object as a valid JSONL line', async () => {
    const docData = {
      id: 'doc-app_use',
      source: 'documentation' as const,
      title: 'app.use()',
      url: 'https://expressjs.com/api.html#app.use',
      text: 'Source:\nExpress Documentation\n\nTitle:\napp.use()',
      metadata: {
        transformedAt: new Date().toISOString(),
        totalSectionsIncluded: 5,
        totalLines: 30,
        estimatedTokens: 120,
      },
    };

    const writtenPath = await writer.writeDocumentJSONL(docData);
    expect(writtenPath).toBe(path.join(testOutputDir, 'app_use.jsonl'));

    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsedLine = JSON.parse(content.trim());
    expect(parsedLine.id).toBe('doc-app_use');
    expect(parsedLine.source).toBe('documentation');
  });
});
