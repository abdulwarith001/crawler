import { describe, it, expect } from 'vitest';
import { z } from 'zod';
import * as cheerio from 'cheerio';
import { RecordValidator } from '../src/validation/schemas.js';
import { ExtractionPipeline } from '../src/engine/pipeline.js';
import { Plugin } from '../src/plugins/plugin.js';
import { CrawledPage } from '../src/types/index.js';

const ArticleSchema = z.object({
  title: z.string().min(1),
  author: z.string(),
  content: z.string(),
});

type Article = z.infer<typeof ArticleSchema>;

class TestArticlePlugin implements Plugin<Article> {
  readonly name = 'TestArticlePlugin';

  canExtract(page: CrawledPage): boolean {
    return page.url.includes('/article/');
  }

  extract(page: CrawledPage, $: cheerio.CheerioAPI): Article | null {
    const title = $('h1').text().trim();
    const author = $('.author').text().trim();
    const content = $('.content').text().trim();

    if (!title) return null;

    return { title, author, content };
  }
}

describe('RecordValidator', () => {
  it('should validate valid data matching Zod schema', () => {
    const validData = { title: 'Test Article', author: 'Jane Doe', content: 'Lorem ipsum' };
    const result = RecordValidator.validate(validData, ArticleSchema);

    expect(result.success).toBe(true);
    expect(result.data).toEqual(validData);
  });

  it('should reject invalid data failing Zod schema validation', () => {
    const invalidData = { title: '', author: 'Jane Doe' }; // Missing content & empty title
    const result = RecordValidator.validate(invalidData, ArticleSchema);

    expect(result.success).toBe(false);
    expect(result.error).toContain('Validation failed');
  });

  it('should handle null/undefined inputs safely', () => {
    expect(RecordValidator.validate(null, ArticleSchema).success).toBe(false);
    expect(RecordValidator.validate(undefined, ArticleSchema).success).toBe(false);
  });
});

describe('ExtractionPipeline', () => {
  const pipeline = new ExtractionPipeline<Article>();
  const plugin = new TestArticlePlugin();

  const validArticlePage: CrawledPage = {
    url: 'https://example.com/article/1',
    parent: null,
    depth: 1,
    status: 200,
    title: 'Article 1',
    html: '<html><body><h1>Breaking News</h1><span class="author">Alice</span><p class="content">Story details...</p></body></html>',
    links: [],
    crawledAt: new Date().toISOString(),
  };

  const nonArticlePage: CrawledPage = {
    url: 'https://example.com/contact',
    parent: null,
    depth: 1,
    status: 200,
    title: 'Contact',
    html: '<html><body><h1>Contact</h1></body></html>',
    links: [],
    crawledAt: new Date().toISOString(),
  };

  it('should successfully parse DOM, extract, and validate valid page', async () => {
    const result = await pipeline.processPage(validArticlePage, plugin, ArticleSchema);

    expect(result.status).toBe('extracted');
    expect(result.record).toEqual({
      title: 'Breaking News',
      author: 'Alice',
      content: 'Story details...',
    });
  });

  it('should skip pages where canExtract returns false', async () => {
    const result = await pipeline.processPage(nonArticlePage, plugin, ArticleSchema);
    expect(result.status).toBe('skipped');
    expect(result.record).toBeUndefined();
  });

  it('should handle pages with missing HTML gracefully', async () => {
    const noHtmlPage = { ...validArticlePage, html: null };
    const result = await pipeline.processPage(noHtmlPage, plugin, ArticleSchema);
    expect(result.status).toBe('no_html');
  });
});
