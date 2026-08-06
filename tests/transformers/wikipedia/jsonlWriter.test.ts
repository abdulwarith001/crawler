import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { JSONLWriter } from '../../../src/transformers/wikipedia/storage/jsonlWriter.js';
import { TransformerConfigLoader } from '../../../src/transformers/wikipedia/config/transformerConfigLoader.js';

describe('JSONLWriter Subsystem', () => {
  const testInputDir = 'output/test_wiki_extracted_input';
  const testOutputDir = 'output/test_wiki_transformed_output';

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

  it('should list and read extracted Wikipedia JSON files', async () => {
    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'operating_system.json'),
      JSON.stringify({ title: 'Operating System', summary: 'An OS manages hardware.' }),
      'utf-8'
    );

    const list = await writer.listExtractedDatasets();
    expect(list).toEqual(['operating_system.json']);

    const content = await writer.readExtractedDataset('operating_system.json');
    expect(content?.title).toBe('Operating System');
  });

  it('should write TransformedWikiDoc object as a valid JSONL line', async () => {
    const docData = {
      id: 'wiki-operating_system',
      source: 'wikipedia' as const,
      title: 'Operating System',
      url: 'https://en.wikipedia.org/wiki/Operating_system',
      text: 'Title:\nOperating System\n\nSummary:\nAn OS manages hardware.',
      metadata: {
        transformedAt: new Date().toISOString(),
        totalSectionsIncluded: 3,
        totalTablesIncluded: 0,
        totalLines: 15,
        estimatedTokens: 70,
      },
    };

    const writtenPath = await writer.writeDocumentJSONL(docData);
    expect(writtenPath).toBe(path.join(testOutputDir, 'operating_system.jsonl'));

    const content = await fs.readFile(writtenPath, 'utf-8');
    const parsedLine = JSON.parse(content.trim());
    expect(parsedLine.id).toBe('wiki-operating_system');
    expect(parsedLine.source).toBe('wikipedia');
  });
});
