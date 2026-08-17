import { describe, it, expect, vi } from 'vitest';
import { DevDocsCollector } from '../../../src/plugins/devdocs/devdocsCollector.js';
import { IDevDocsClient } from '../../../src/plugins/devdocs/client/devdocsClient.js';
import { DevDocsStorage } from '../../../src/plugins/devdocs/storage/devdocsStorage.js';

describe('DevDocsCollector', () => {
  it('should collect and bundle documentation sets from mock client', async () => {
    const mockClient: IDevDocsClient = {
      fetchManifest: vi.fn().mockResolvedValue([
        {
          name: 'React',
          slug: 'react',
          type: 'react',
          mtime: 1700000000,
        },
      ]),
      fetchIndex: vi.fn().mockResolvedValue({
        entries: [
          { name: 'useState', path: 'hooks/useState', type: 'hook' },
        ],
      }),
      fetchDatabase: vi.fn().mockResolvedValue({
        'hooks/useState': '<h1>useState</h1><p>State hook documentation.</p>',
      }),
    };

    const mockStorage = {
      isDatasetFresh: vi.fn().mockResolvedValue(false),
      saveRawDataset: vi.fn().mockResolvedValue('output/raw/devdocs/react.json'),
      loadRawDataset: vi.fn().mockResolvedValue(null),
    } as unknown as DevDocsStorage;

    const collector = new DevDocsCollector(mockClient, mockStorage);
    const results = await collector.collect({
      slugs: ['react'],
      concurrency: 1,
      requestTimeoutMs: 5000,
      outputDir: 'output/raw/devdocs',
      forceRefresh: false,
    });

    expect(results).toHaveLength(1);
    expect(results[0].slug).toBe('react');
    expect(results[0].totalArticles).toBe(1);
    expect(results[0].entries[0].title).toBe('useState');
    expect(results[0].entries[0].html).toContain('State hook documentation');
    expect(mockStorage.saveRawDataset).toHaveBeenCalledTimes(1);
  });
});
