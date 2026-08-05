import * as cheerio from 'cheerio';
import { URLNormalizer } from './urlNormalizer.js';

export interface ExtractedData {
  title: string | null;
  links: string[];
}

/**
 * LinkExtractor responsibility:
 * Fast HTML DOM parsing using Cheerio to extract the page title and all outbound links.
 */
export class LinkExtractor {
  /**
   * Parses raw HTML string and extracts the document title and normalized links.
   *
   * @param html Raw HTML response body
   * @param baseUrl The base URL of the document (used to resolve relative links)
   * @returns Object containing page title and unique array of normalized absolute URLs
   */
  static extract(html: string, baseUrl: string): ExtractedData {
    if (!html || typeof html !== 'string') {
      return { title: null, links: [] };
    }

    const $ = cheerio.load(html);

    // Extract page title
    const rawTitle = $('title').first().text().trim();
    const title = rawTitle.length > 0 ? rawTitle : null;

    const extractedLinks = new Set<string>();

    // Query all anchor elements with an href attribute
    $('a[href]').each((_, element) => {
      const href = $(element).attr('href');
      if (!href) return;

      const normalizedUrl = URLNormalizer.normalize(href, baseUrl);
      if (normalizedUrl) {
        extractedLinks.add(normalizedUrl);
      }
    });

    return {
      title,
      links: Array.from(extractedLinks),
    };
  }
}
