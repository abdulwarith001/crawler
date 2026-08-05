import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { JsonStorage } from '../src/storage/jsonStorage.js';
import { CrawledPage } from '../src/types/index.js';

describe('JsonStorage', () => {
  const testOutputDir = path.join(process.cwd(), 'tests', 'output_tmp');
  const testOutputFile = path.join(testOutputDir, 'crawl.json');

  afterEach(async () => {
    try {
      await fs.rm(testOutputDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error if directory does not exist
    }
  });

  const samplePage: CrawledPage = {
    url: 'https://example.com/page1',
    parent: null,
    depth: 0,
    status: 200,
    title: 'Page 1',
    html: '<html><body>Hello</body></html>',
    links: ['https://example.com/page2'],
    crawledAt: new Date().toISOString(),
  };

  it('should store page with HTML when saveHtml is true', async () => {
    const storage = new JsonStorage({ outputPath: testOutputFile, saveHtml: true });
    await storage.savePage(samplePage);
    await storage.finish();

    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    const parsed = JSON.parse(fileContent);

    expect(parsed).toHaveLength(1);
    expect(parsed[0].url).toBe('https://example.com/page1');
    expect(parsed[0].html).toBe('<html><body>Hello</body></html>');
  });

  it('should strip HTML content when saveHtml is false', async () => {
    const storage = new JsonStorage({ outputPath: testOutputFile, saveHtml: false });
    await storage.savePage(samplePage);
    await storage.finish();

    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    const parsed = JSON.parse(fileContent);

    expect(parsed).toHaveLength(1);
    expect(parsed[0].html).toBeNull();
    expect(parsed[0].title).toBe('Page 1');
  });

  it('should format output as pretty-printed JSON', async () => {
    const storage = new JsonStorage({ outputPath: testOutputFile });
    await storage.savePage(samplePage);
    await storage.finish();

    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    expect(fileContent).toContain('\n    "url": "https://example.com/page1"');
  });
});
