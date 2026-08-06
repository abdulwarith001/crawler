import * as cheerio from 'cheerio';
import { DocLink } from '../types/index.js';

/**
 * LinkExtractor Subsystem:
 * Extracts <a> anchor hyperlinks from Cheerio DOM objects,
 * resolving text labels, href target URLs, and internal vs external link scope.
 */
export class LinkExtractor {
  /**
   * Extracts anchor hyperlinks from Cheerio DOM instance.
   *
   * @param $ CheerioAPI instance
   * @param pageUrl Optional base URL for determining internal/external status
   * @returns Array of DocLink objects
   */
  public extractLinks($: cheerio.CheerioAPI, pageUrl?: string): DocLink[] {
    const links: DocLink[] = [];

    let baseHost = '';
    if (pageUrl) {
      try {
        baseHost = new URL(pageUrl).hostname;
      } catch {
        // Ignore invalid base URL
      }
    }

    $('a[href]').each((_, el) => {
      const a = $(el);
      const href = a.attr('href')?.trim() || '';
      const text = a.text().trim();

      if (!href || href.startsWith('javascript:')) return;

      let isInternal = true;
      if (href.startsWith('http://') || href.startsWith('https://')) {
        try {
          const targetHost = new URL(href).hostname;
          isInternal = baseHost ? targetHost === baseHost : false;
        } catch {
          isInternal = false;
        }
      }

      links.push({
        text,
        href,
        isInternal,
      });
    });

    return links;
  }
}
