import * as cheerio from 'cheerio';
import type { BookChapter } from '../../../plugins/books/types/index.js';
import { IllustrationHandler } from '../cleaners/illustrationHandler.js';
import type { ParsedBookContent } from './textParser.js';

export class HtmlParser {
  static parse(rawHtml: string, fallbackTitle?: string): ParsedBookContent {
    const $ = cheerio.load(rawHtml);

    // Remove technical boilerplate, scripts, styles, navigation, ads
    $('script, style, noscript, iframe, nav, header, footer, aside, .nav, .menu, .sidebar, .ad, .ads, .cookie, .banner').remove();

    // Extract title
    let title: string | undefined = $('meta[property="og:title"]').attr('content') || $('title').text().trim() || $('h1').first().text().trim() || fallbackTitle;
    if (title) {
      title = title.replace(/\s+/g, ' ').trim();
    }

    // Extract author
    let author: string | undefined =
      $('meta[name="author"]').attr('content') ||
      $('meta[property="book:author"]').attr('content') ||
      $('.author, .byline').first().text().trim() ||
      undefined;

    if (author) {
      author = author.replace(/^by\s+/i, '').replace(/\s+/g, ' ').trim();
    }

    // Identify main container or fallback to body
    const mainRoot = $('main, article, #content, .content, .book, body').first();
    const sections: BookChapter[] = [];
    let currentSectionTitle: string | undefined = undefined;
    let currentSectionBlocks: string[] = [];

    mainRoot.find('h1, h2, h3, h4, h5, h6, p, blockquote, pre, ul, ol, table, figure, figcaption, img').each((_, el) => {
      const tag = el.tagName.toLowerCase();
      const $el = $(el);

      if (tag === 'img' || tag === 'figure' || tag === 'figcaption') {
        const caption = IllustrationHandler.extractElementCaption($el, $);
        if (caption) {
          currentSectionBlocks.push(caption);
        }
        return;
      }

      const text = $el.text().trim();
      if (!text) return;

      if (/^h[1-6]$/.test(tag)) {
        if (currentSectionBlocks.length > 0) {
          sections.push({
            title: currentSectionTitle,
            content: currentSectionBlocks.join('\n\n'),
          });
          currentSectionBlocks = [];
        }
        currentSectionTitle = text;
      } else if (tag === 'blockquote') {
        currentSectionBlocks.push(`> ${text}`);
      } else if (tag === 'pre') {
        currentSectionBlocks.push(`\`\`\`\n${text}\n\`\`\``);
      } else {
        currentSectionBlocks.push(text);
      }
    });

    if (currentSectionBlocks.length > 0) {
      sections.push({
        title: currentSectionTitle,
        content: currentSectionBlocks.join('\n\n'),
      });
    }

    // Assemble continuous full text preserving actual layout
    const fullBlocks: string[] = [];
    if (title) fullBlocks.push(`# ${title}`);
    if (author) fullBlocks.push(`*By ${author}*`);

    for (const sec of sections) {
      if (sec.title && (!title || sec.title.toLowerCase() !== title.toLowerCase())) {
        fullBlocks.push(`## ${sec.title}`);
      }
      if (sec.content && sec.content.trim().length > 0) {
        fullBlocks.push(sec.content);
      }
    }

    return {
      title,
      author,
      chapters: sections.length > 0 ? sections : [{ content: $.text().trim() }],
      fullText: fullBlocks.join('\n\n').trim(),
    };
  }
}
