import { describe, it, expect, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocStorage } from '../../src/plugins/documentation/storage/docStorage.js';
import { DocConfigLoader } from '../../src/plugins/documentation/config/docConfigLoader.js';

describe('DocStorage', () => {
  const testOutputDir = path.join(process.cwd(), '.test-output-documentation');
  const config = new DocConfigLoader().load({
    seedUrl: 'https://react.dev',
    outputDir: testOutputDir,
  });
  const storage = new DocStorage(config);

  afterEach(async () => {
    try {
      await fs.rm(testOutputDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should extract domain slug correctly', () => {
    expect(storage.getDomainSlug('https://react.dev/learn')).toBe('react.dev');
    expect(storage.getDomainSlug('https://www.typescriptlang.org/docs')).toBe('typescriptlang.org');
  });

  it('should save RawDocDataset to disk as JSON', async () => {
    const savedPath = await storage.saveDataset({
      domain: 'react.dev',
      seedUrl: 'https://react.dev',
      totalPages: 1,
      collectedAt: new Date().toISOString(),
      pages: [
        {
          url: 'https://react.dev/',
          title: 'React',
          status: 200,
          depth: 0,
          html: '<html>...</html>',
          headers: {},
          language: 'en',
          collectedAt: new Date().toISOString(),
          links: [],
        },
      ],
    });

    expect(savedPath).toContain('react.dev.json');
    const content = await fs.readFile(savedPath, 'utf-8');
    const parsed = JSON.parse(content);
    expect(parsed.domain).toBe('react.dev');
    expect(parsed.pages).toHaveLength(1);
  });
});
