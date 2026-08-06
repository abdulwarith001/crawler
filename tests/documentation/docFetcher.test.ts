import { describe, it, expect } from 'vitest';
import { IDocFetcher } from '../../src/plugins/documentation/fetcher/fetcherInterface.js';
import { RawDocPage } from '../../src/plugins/documentation/types/index.js';

export class MockDocFetcher implements IDocFetcher {
  public pagesMap = new Map<string, RawDocPage>();

  async fetchPage(url: string, depth: number): Promise<RawDocPage | null> {
    const page = this.pagesMap.get(url);
    if (!page) {
      return {
        url,
        title: 'Mock Title',
        status: 200,
        depth,
        html: '<html><head><title>Mock Title</title></head><body><a href="/learn">Learn</a></body></html>',
        headers: { 'content-type': 'text/html' },
        language: 'en',
        collectedAt: new Date().toISOString(),
        links: ['/learn'],
      };
    }
    return page;
  }
}

describe('MockDocFetcher', () => {
  it('should fetch raw doc page and return page structure', async () => {
    const fetcher = new MockDocFetcher();
    const page = await fetcher.fetchPage('https://react.dev', 0);

    expect(page).not.toBeNull();
    expect(page?.url).toBe('https://react.dev');
    expect(page?.status).toBe(200);
    expect(page?.links).toEqual(['/learn']);
    expect(page?.html).toContain('Mock Title');
  });
});
