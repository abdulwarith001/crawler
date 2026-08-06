import { describe, it, expect, vi } from 'vitest';
import { WikipediaCollector } from '../../src/plugins/wikipedia/wikipediaCollector.js';
import { IWikiFetcher } from '../../src/plugins/wikipedia/fetcher/wikiFetcherInterface.js';
import { IWikiQueue } from '../../src/plugins/wikipedia/queue/queueInterface.js';
import { WikiStorage } from '../../src/plugins/wikipedia/storage/wikiStorage.js';
import { WikiConfigLoader } from '../../src/plugins/wikipedia/config/wikiConfigLoader.js';

describe('WikipediaCollector Master Orchestrator', () => {
  const configLoader = new WikiConfigLoader();

  it('should orchestrate seed article crawling and format output logs correctly', async () => {
    const mockFetcher: IWikiFetcher = {
      fetchArticle: vi.fn().mockImplementation(async (url: string, depth: number) => {
        return {
          url,
          title: 'Artificial intelligence',
          depth,
          html: '<html><body><p>AI Body</p></body></html>',
          categories: ['Computer science'],
          references: [],
          links: ['https://en.wikipedia.org/wiki/Machine_learning'],
          collectedAt: new Date().toISOString(),
        };
      }),
    };

    let queueItems = [
      {
        url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
        depth: 0,
        parentUrl: null,
      },
    ];

    const mockQueue: IWikiQueue = {
      enqueue: vi.fn().mockReturnValue(true),
      dequeue: vi.fn().mockImplementation(() => queueItems.shift()),
      size: vi.fn().mockImplementation(() => queueItems.length),
      isEmpty: vi.fn().mockImplementation(() => queueItems.length === 0),
      isVisited: vi.fn().mockReturnValue(false),
      markVisited: vi.fn().mockReturnValue(undefined),
      getVisitedCount: vi.fn().mockReturnValue(1),
      saveCheckpoint: vi.fn().mockResolvedValue(undefined),
      loadCheckpoint: vi.fn().mockResolvedValue(false),
      clearCheckpoint: vi.fn().mockResolvedValue(undefined),
    };

    const testOutputDir = 'output/test_wikipedia_orchestrator';
    const config = configLoader.load({
      seeds: ['Artificial intelligence'],
      maxPages: 1,
      outputDir: testOutputDir,
    });

    const storage = new WikiStorage(config);
    const collector = new WikipediaCollector(mockFetcher, mockQueue, storage);

    const logs: string[] = [];
    const datasets = await collector.collect(
      {
        seeds: ['Artificial intelligence'],
        maxPages: 1,
        outputDir: testOutputDir,
        requestDelayMs: 0,
      },
      (msg) => logs.push(msg)
    );

    expect(datasets.length).toBe(1);
    expect(datasets[0].seed).toBe('Artificial intelligence');
    expect(datasets[0].totalArticles).toBe(1);

    const fullLog = logs.join('\n');
    expect(fullLog).toContain('Starting Wikipedia Collector');
    expect(fullLog).toContain('Seed:\nArtificial intelligence');
    expect(fullLog).toContain('Visited:\n1 articles');
    expect(fullLog).toContain('Saved:\noutput/test_wikipedia_orchestrator/artificial_intelligence.json');
  });
});
