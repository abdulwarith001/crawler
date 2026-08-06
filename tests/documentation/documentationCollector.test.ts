import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocumentationCollector } from '../../src/plugins/documentation/documentationCollector.js';
import { MockDocFetcher } from './docFetcher.test.js';
import { BfsQueue } from '../../src/plugins/documentation/queue/bfsQueue.js';
import { DocConfigLoader } from '../../src/plugins/documentation/config/docConfigLoader.js';

describe('DocumentationCollector Orchestrator', () => {
  const testOutputDir = path.join(process.cwd(), '.test-doc-collector-output');
  const testCacheDir = path.join(process.cwd(), '.test-doc-collector-cache');

  beforeEach(async () => {
    await fs.mkdir(testOutputDir, { recursive: true });
    await fs.mkdir(testCacheDir, { recursive: true });
  });

  afterEach(async () => {
    try {
      await fs.rm(testOutputDir, { recursive: true, force: true });
      await fs.rm(testCacheDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should run full BFS documentation crawl and save dataset JSON', async () => {
    const config = new DocConfigLoader().load({
      seedUrl: 'https://react.dev',
      outputDir: testOutputDir,
      cacheDir: testCacheDir,
      maxPages: 5,
      requestDelayMs: 0,
    });

    const fetcher = new MockDocFetcher();
    fetcher.pagesMap.set('https://react.dev', {
      url: 'https://react.dev',
      title: 'React',
      status: 200,
      depth: 0,
      html: '<html><body><a href="/learn">Learn</a></body></html>',
      headers: {},
      language: 'en',
      collectedAt: new Date().toISOString(),
      links: ['/learn'],
    });

    fetcher.pagesMap.set('https://react.dev/learn', {
      url: 'https://react.dev/learn',
      title: 'Quick Start',
      status: 200,
      depth: 1,
      html: '<html><body><h1>Quick Start</h1></body></html>',
      headers: {},
      language: 'en',
      collectedAt: new Date().toISOString(),
      links: [],
    });

    const queue = new BfsQueue(config);
    const collector = new DocumentationCollector(queue, fetcher);

    const logs: string[] = [];
    const dataset = await collector.collect(config, (msg) => logs.push(msg));

    expect(dataset.domain).toBe('react.dev');
    expect(dataset.pages).toHaveLength(2);
    expect(logs.some((l) => l.includes('Starting Documentation Collector'))).toBe(true);
    expect(logs.some((l) => l.includes('Visited:'))).toBe(true);

    const savedFile = path.join(testOutputDir, 'react.dev.json');
    const exists = await fs.stat(savedFile);
    expect(exists.isFile()).toBe(true);
  });
});
