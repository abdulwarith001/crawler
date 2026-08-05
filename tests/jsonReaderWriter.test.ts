import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { JsonReader } from '../src/storage/jsonReader.js';
import { JsonWriter } from '../src/storage/jsonWriter.js';
import { CrawledPage } from '../src/types/index.js';

describe('JsonReader & JsonWriter', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'reader_writer_tmp');
  const crawlFile = path.join(tmpDir, 'crawl.json');
  const extractedFile = path.join(tmpDir, 'extracted.json');

  afterEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  const mockPages: CrawledPage[] = [
    {
      url: 'https://example.com/page1',
      parent: null,
      depth: 0,
      status: 200,
      title: 'Page 1',
      html: '<html><body>Content 1</body></html>',
      links: [],
      crawledAt: new Date().toISOString(),
    },
  ];

  it('should write and read CrawledPage JSON files accurately', async () => {
    await JsonWriter.write(crawlFile, mockPages);

    const readBack = await JsonReader.read(crawlFile);
    expect(readBack).toEqual(mockPages);
  });

  it('should throw descriptive error when reading non-existent file', async () => {
    await expect(JsonReader.read('/path/does/not/exist.json')).rejects.toThrow('Failed to read crawler dataset');
  });

  it('should throw error when JSON content is not an array', async () => {
    const invalidFile = path.join(tmpDir, 'invalid.json');
    await fs.mkdir(tmpDir, { recursive: true });
    await fs.writeFile(invalidFile, JSON.stringify({ not: 'an array' }), 'utf-8');

    await expect(JsonReader.read(invalidFile)).rejects.toThrow('expected a JSON array');
  });

  it('should format extracted dataset as pretty-printed UTF-8 JSON', async () => {
    const extractedData = [{ brand: 'FIRMAN', power: '5.5KW' }];
    await JsonWriter.write(extractedFile, extractedData);

    const content = await fs.readFile(extractedFile, 'utf-8');
    expect(content).toContain('\n  {\n    "brand": "FIRMAN"');
  });
});
