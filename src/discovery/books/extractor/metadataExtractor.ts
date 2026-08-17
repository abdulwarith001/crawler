import * as cheerio from 'cheerio';
import * as path from 'node:path';

export interface ExtractedHtmlMetadata {
  title?: string;
  author?: string;
  category?: string;
  license?: string;
}

export class MetadataExtractor {
  /**
   * Cleans raw title strings from download buttons, file extensions, and noisy boilerplate.
   */
  static cleanTitle(rawTitle: string): string {
    if (!rawTitle) return '';

    let title = rawTitle
      .replace(/\.(pdf|epub|txt|html|md|docx?)$/i, '')
      .replace(/[\[\(][^\]\)]*?(?:PDF|EPUB|TXT|Download|Direct Link|Full Text)[^\]\)]*?[\]\)]/gi, '')
      .replace(/\b(PDF|EPUB|TXT|Download|Full Text|Read Online|Free Download|Open Textbook)\b/gi, '')
      .replace(/^[\d\s.\-_]+/, '') // Leading index numbers like "01. " or "1 - "
      .replace(/[\s\t\r\n]+/g, ' ')
      .trim();

    // If cleaning emptied it, fallback to input trimmed
    if (title.length === 0) {
      title = rawTitle.trim();
    }

    return title;
  }

  /**
   * Extracts book title from URL fallback when HTML metadata is absent.
   */
  static titleFromUrl(url: string): string {
    try {
      const parsed = new URL(url);
      const pathname = parsed.pathname;
      const basename = path.basename(pathname);
      const raw = basename.replace(/\.[^/.]+$/, ''); // Remove extension
      const decoded = decodeURIComponent(raw)
        .replace(/[-_+]/g, ' ')
        .replace(/^[a-f0-9]{8,64}\b/i, '') // Remove hash prefixes
        .trim();
      return this.cleanTitle(decoded) || 'Untitled Book';
    } catch {
      return 'Untitled Book';
    }
  }

  /**
   * Extracts rich metadata from an HTML document or book landing page.
   */
  static extractFromHtml(html: string, pageUrl: string): ExtractedHtmlMetadata {
    const $ = cheerio.load(html);
    const result: ExtractedHtmlMetadata = {};

    // 1. Title Extraction
    const citationTitle = $('meta[name="citation_title"]').attr('content');
    const ogTitle = $('meta[property="og:title"]').attr('content');
    const twitterTitle = $('meta[name="twitter:title"]').attr('content');
    const dcTitle = $('meta[name="DC.title"], meta[name="dc.title"]').attr('content');
    const headingTitle = $('h1.book-title, h1.title, .book-header h1, h1').first().text().trim();
    const docTitle = $('title').first().text().trim();

    const candidateTitle = citationTitle || ogTitle || dcTitle || twitterTitle || headingTitle || docTitle;
    if (candidateTitle) {
      result.title = this.cleanTitle(candidateTitle);
    }

    // 2. Author Extraction
    const citationAuthor = $('meta[name="citation_author"]').map((_, el) => $(el).attr('content')).get().join(', ');
    const metaAuthor = $('meta[name="author"]').attr('content');
    const dcCreator = $('meta[name="DC.creator"], meta[name="dc.creator"]').attr('content');
    const authorEl = $('.author, .book-author, .byline, [itemprop="author"]').first().text().trim();

    const candidateAuthor = citationAuthor || metaAuthor || dcCreator || authorEl;
    if (candidateAuthor) {
      result.author = candidateAuthor
        .replace(/^by\s+/i, '')
        .replace(/\s+/g, ' ')
        .trim();
    } else {
      // Look for "by Author Name" in text
      const bodyText = $('body').text();
      const byMatch = bodyText.match(/\bby\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b/);
      if (byMatch) {
        result.author = byMatch[1].trim();
      }
    }

    // 3. Category / Subject Extraction
    const breadcrumbs = $('.breadcrumb, .breadcrumbs, [aria-label="breadcrumb"]')
      .find('a')
      .map((_, el) => $(el).text().trim())
      .get()
      .filter((t) => t.length > 0 && !/home|catalog|textbooks|books/i.test(t));

    if (breadcrumbs.length > 0) {
      result.category = breadcrumbs.join(' > ');
    } else {
      const metaSubject = $('meta[name="keywords"], meta[name="DC.subject"]').attr('content');
      if (metaSubject) {
        result.category = metaSubject.split(',')[0].trim();
      }
    }

    // 4. License Extraction
    const licenseElement = $('link[rel="license"], a[rel="license"], a[href*="creativecommons.org"], link[href*="creativecommons.org"]').first();
    if (licenseElement.length > 0) {
      const href = licenseElement.attr('href') || '';
      const text = licenseElement.text().trim();
      if (href.includes('/by/4.0')) result.license = 'CC BY 4.0';
      else if (href.includes('/by-sa/4.0')) result.license = 'CC BY-SA 4.0';
      else if (href.includes('/by-nc/4.0')) result.license = 'CC BY-NC 4.0';
      else if (href.includes('/by-nc-sa/4.0')) result.license = 'CC BY-NC-SA 4.0';
      else if (href.includes('publicdomain') || href.includes('zero/1.0')) result.license = 'Public Domain / CC0';
      else if (text) result.license = text;
      else result.license = href;
    }

    return result;
  }
}
