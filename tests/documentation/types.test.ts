import { describe, it, expect } from 'vitest';
import {
  QueueItemSchema,
  RawDocPageSchema,
  RawDocDatasetSchema,
} from '../../src/plugins/documentation/types/index.js';

describe('Documentation Domain Schemas', () => {
  it('should validate valid QueueItem', () => {
    const valid = QueueItemSchema.parse({
      url: 'https://react.dev/learn',
      depth: 1,
      parentUrl: 'https://react.dev/',
    });

    expect(valid.url).toBe('https://react.dev/learn');
    expect(valid.depth).toBe(1);
    expect(valid.parentUrl).toBe('https://react.dev/');
  });

  it('should validate valid RawDocPage', () => {
    const page = RawDocPageSchema.parse({
      url: 'https://react.dev/learn/thinking-in-react',
      title: 'Thinking in React',
      status: 200,
      depth: 2,
      html: '<html><body><h1>Thinking in React</h1></body></html>',
      headers: { 'content-type': 'text/html' },
      language: 'en',
      collectedAt: new Date().toISOString(),
      links: ['https://react.dev/learn/describing-the-ui'],
    });

    expect(page.url).toBe('https://react.dev/learn/thinking-in-react');
    expect(page.status).toBe(200);
    expect(page.html).toContain('Thinking in React');
    expect(page.links).toHaveLength(1);
  });

  it('should validate valid RawDocDataset', () => {
    const dataset = RawDocDatasetSchema.parse({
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

    expect(dataset.domain).toBe('react.dev');
    expect(dataset.pages).toHaveLength(1);
  });
});
