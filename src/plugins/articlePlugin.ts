import { z } from 'zod';
import type { CheerioAPI } from 'cheerio';
import { Plugin } from './plugin.js';
import { CrawledPage } from '../types/index.js';

export const ArticleSchema = z.object({
  title: z.string().min(1),
  author: z.string(),
  publishedAt: z.string(),
  content: z.string().min(1),
  tags: z.array(z.string()),
  url: z.string().url(),
});

export type ArticleData = z.infer<typeof ArticleSchema>;

/**
 * ArticlePlugin responsibility:
 * Extracts blog posts, engineering logs, and technical documentation articles.
 */
export class ArticlePlugin implements Plugin<ArticleData> {
  readonly name = 'ArticlePlugin';

  canExtract(page: CrawledPage, $: CheerioAPI): boolean {
    if (page.status !== 200 || !page.html) return false;
    if (page.url.endsWith('.txt') || page.url.endsWith('.json')) return false;

    return (
      $('article').length > 0 ||
      $('main').length > 0 ||
      $('#content').length > 0 ||
      $('.main-page-content').length > 0 ||
      $('#article-body').length > 0 ||
      $('.post-content').length > 0 ||
      page.url.includes('/docs/') ||
      page.url.includes('/blog/') ||
      page.url.includes('/article/')
    );
  }

  extract(page: CrawledPage, $: CheerioAPI): ArticleData | null {
    // 1. Extract Title
    const title = $('h1.crayons-article__header__title, article h1, main h1, #content h1, .post-title, h1').first().text().trim() || page.title || '';

    // 2. Extract Author
    let author = $('.author-name, [rel="author"], .author, .byline, meta[name="author"]').first().text().trim();
    if (!author) {
      author = $('meta[name="author"]').attr('content') || '';
    }
    if (!author) {
      author = page.url.includes('developer.mozilla.org') ? 'MDN Contributors' : 'Anonymous';
    }

    // 3. Extract Published Date (prefer <time datetime="..."> attribute)
    let publishedAt = $('time[datetime]').first().attr('datetime') ||
                      $('time').first().attr('datetime') ||
                      $('time, .date, meta[property="article:published_time"]').first().text().trim() ||
                      new Date().toISOString().split('T')[0];

    // 4. Extract Pure Article Body Content
    const bodySelector = '#article-body, .crayons-article__body, .article-body, #post-body, .main-page-content, main, #content, .post-content, .entry-content, .markdown-body, article';
    const $article = $(bodySelector).first().clone();

    // Strip inline scripts, styles, SVGs, header/footer chrome, comment sections, sidebar nav, feedback prompts
    $article.find('script, style, svg, iframe, noscript, nav, header, footer, .sidebar, .crayons-article__actions, .comments-container, .crayons-article__header, .crayons-article__subheader, .helpful-container, #content-footer, .metadata-authors, .article-footer').remove();


    let content = $article.text().replace(/\s+/g, ' ').trim();
    if (!content) {
      content = $('p').text().replace(/\s+/g, ' ').trim();
    }

    // 5. Extract Tags
    const tags: string[] = [];
    $('.tag, .category, [rel="tag"], .crayons-tag, .breadcrumbs a').each((_, el) => {
      const tag = $(el).text().replace(/^#/, '').trim();
      if (tag && tag.length < 30 && !tags.includes(tag)) {
        tags.push(tag);
      }
    });

    if (!title || !content || content.length < 50) {
      return null;
    }

    return {
      title,
      author,
      publishedAt,
      content,
      tags,
      url: page.url,
    };
  }
}
