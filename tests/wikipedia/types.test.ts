import { describe, it, expect } from 'vitest';
import {
  WikiArticleSchema,
  RawWikiDatasetSchema,
  QueueItemSchema,
} from '../../src/plugins/wikipedia/types/index.js';

describe('Wikipedia Domain Types & Zod Schemas', () => {
  it('should validate a QueueItem object correctly', () => {
    const itemData = {
      url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      depth: 0,
      parentUrl: null,
    };

    const parsed = QueueItemSchema.parse(itemData);
    expect(parsed.url).toBe('https://en.wikipedia.org/wiki/Artificial_intelligence');
    expect(parsed.depth).toBe(0);
    expect(parsed.parentUrl).toBeNull();
  });

  it('should validate a complete WikiArticle record with raw HTML, infobox, and categories', () => {
    const articleData = {
      url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      title: 'Artificial intelligence',
      depth: 1,
      html: '<html><body><div class="mw-parser-output"><p>AI article</p></div></body></html>',
      infoboxHtml: '<table class="infobox"><tr><th>Topic</th><td>AI</td></tr></table>',
      categories: ['Artificial intelligence', 'Computer science'],
      references: ['https://example.com/ref1', 'https://example.com/ref2'],
      links: [
        'https://en.wikipedia.org/wiki/Machine_learning',
        'https://en.wikipedia.org/wiki/Deep_learning',
      ],
      revision: '123456789',
      collectedAt: '2026-08-06T12:00:00.000Z',
    };

    const parsed = WikiArticleSchema.parse(articleData);
    expect(parsed.title).toBe('Artificial intelligence');
    expect(parsed.categories.length).toBe(2);
    expect(parsed.infoboxHtml).toContain('infobox');
    expect(parsed.links.length).toBe(2);
  });

  it('should validate a RawWikiDataset container schema', () => {
    const datasetData = {
      seed: 'Artificial intelligence',
      seedUrl: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      totalArticles: 1,
      collectedAt: '2026-08-06T12:00:00.000Z',
      articles: [
        {
          url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
          title: 'Artificial intelligence',
          depth: 0,
          html: '<p>AI content</p>',
          categories: ['Computer science'],
          references: [],
          links: [],
          collectedAt: '2026-08-06T12:00:00.000Z',
        },
      ],
    };

    const parsed = RawWikiDatasetSchema.parse(datasetData);
    expect(parsed.seed).toBe('Artificial intelligence');
    expect(parsed.totalArticles).toBe(1);
    expect(parsed.articles[0].title).toBe('Artificial intelligence');
  });
});
