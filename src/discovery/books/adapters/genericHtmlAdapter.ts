import axios from 'axios';
import * as cheerio from 'cheerio';
import pLimit from 'p-limit';
import type { BookFormat, BookSourceAdapter, DiscoveryConfig, RawBookCandidate } from '../types.js';
import { MetadataExtractor } from '../extractor/metadataExtractor.js';
import type { DiscoveryCacheManager } from '../cache/discoveryCache.js';
import { CrawlPriorityQueue } from '../queue/priorityQueue.js';

export class GenericHtmlAdapter implements BookSourceAdapter {
  name = 'GenericHtmlAdapter';

  canHandle(sourceUrl: string): boolean {
    const lower = sourceUrl.toLowerCase();
    if (lower.includes('gutendex.com') || lower.includes('openstax.org') || lower.includes('standardebooks.org') || lower.includes('libretexts.org')) {
      return false; // Handled by specialized API adapters
    }
    return true; // Fallback for all generic HTML portals
  }

  async discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void = console.log,
    cache?: DiscoveryCacheManager
  ): Promise<RawBookCandidate[]> {
    log(`[DISCOVERY] Starting source: ${sourceUrl}`);

    const sourceDomain = this.extractDomain(sourceUrl);
    const allowedDomains = config.allowedDomains.length > 0
      ? config.allowedDomains.map((d) => d.toLowerCase())
      : [sourceDomain.toLowerCase()];

    const visitedPages = new Set<string>();
    const discoveredCandidates: RawBookCandidate[] = [];
    const candidateUrlsSeen = new Set<string>();

    // Load from cache if available
    if (cache) {
      const cachedCandidates = cache.getCandidates();
      for (const cand of cachedCandidates) {
        candidateUrlsSeen.add(this.normalizeUrl(cand.url));
        if (cand.sourceUrl === sourceUrl) {
          discoveredCandidates.push(cand);
        }
      }
    }

    const queue = new CrawlPriorityQueue();
    queue.push(sourceUrl, 0);

    let pagesCrawledCount = 0;

    while (!queue.isEmpty() && pagesCrawledCount < config.maxPages && discoveredCandidates.length < config.maxBooks) {
      const current = queue.pop()!;
      const normalizedCurrentUrl = this.normalizeUrl(current.url);

      if (visitedPages.has(normalizedCurrentUrl) || (cache && cache.isPageVisited(normalizedCurrentUrl))) {
        continue;
      }
      visitedPages.add(normalizedCurrentUrl);
      if (cache) {
        await cache.recordVisitedPage(normalizedCurrentUrl);
      }
      pagesCrawledCount++;

      log(`[DISCOVERY] Crawling [Score: ${current.score}]: ${current.url}`);

      if (config.requestDelayMs > 0 && pagesCrawledCount > 1) {
        await new Promise((r) => setTimeout(r, config.requestDelayMs));
      }

      let html = '';
      try {
        const response = await axios.get(current.url, {
          timeout: config.requestTimeoutMs,
          headers: { 'User-Agent': config.userAgent },
          maxRedirects: 5,
          responseType: 'text',
        });

        // Ensure we actually got HTML
        const contentType = String(response.headers['content-type'] || '').toLowerCase();
        if (!contentType.includes('text/html') && !contentType.includes('application/xhtml')) {
          // If the source URL itself is a direct book file
          const directFormat = this.detectDirectFormat(current.url, contentType);
          if (directFormat) {
            discoveredCandidates.push({
              url: current.url,
              sourceUrl,
              sourceDomain,
              contextTitle: MetadataExtractor.titleFromUrl(current.url),
              formatHint: directFormat,
            });
          }
          continue;
        }

        html = response.data;
      } catch (err: any) {
        log(`[DISCOVERY] ⚠️ Failed to fetch page "${current.url}": ${err.message}`);
        continue;
      }

      const $ = cheerio.load(html);
      const links = $('a[href]');
      log(`[DISCOVERY] Links found: ${links.length}`);

      const pageMetadata = MetadataExtractor.extractFromHtml(html, current.url);

      // Check if current page is itself a book landing page with a direct download button
      const downloadLinksOnPage: Array<{ href: string; format: BookFormat; text: string }> = [];

      links.each((_, el) => {
        const rawHref = $(el).attr('href');
        if (!rawHref) return;

        const resolvedUrl = this.resolveUrl(rawHref, current.url);
        if (!resolvedUrl) return;

        const linkText = $(el).text().trim();
        const titleAttr = $(el).attr('title') || '';
        const ariaLabel = $(el).attr('aria-label') || '';
        const combinedText = `${linkText} ${titleAttr} ${ariaLabel}`.trim();

        // 1. Direct Book Download Link Check
        const directFormat = this.detectDirectFormat(resolvedUrl, '');
        if (directFormat) {
          downloadLinksOnPage.push({ href: resolvedUrl, format: directFormat, text: combinedText });
          return;
        }

        // 2. Check for book download pattern in URL or Anchor
        if (this.isBookDownloadLink(resolvedUrl, combinedText)) {
          const guessedFormat = this.guessFormat(resolvedUrl, combinedText);
          downloadLinksOnPage.push({ href: resolvedUrl, format: guessedFormat, text: combinedText });
          return;
        }

        // 3. Queue Navigation, Pagination, Category, and Landing Page Links
        if (current.depth < config.maxDepth && queue.size() < config.maxPages * 3) {
          const linkDomain = this.extractDomain(resolvedUrl).toLowerCase();
          if (allowedDomains.includes(linkDomain)) {
            const normResolved = this.normalizeUrl(resolvedUrl);
            if (!visitedPages.has(normResolved) && this.isRelevantCrawlLink(resolvedUrl, combinedText)) {
              // Log pagination if explicit
              if (/page|pagination|next|\bp=\d+/i.test(resolvedUrl) || /next|page\s+\d+/i.test(combinedText)) {
                log(`[DISCOVERY] Following pagination: ${resolvedUrl}`);
              }
              queue.push(resolvedUrl, current.depth + 1, current.category || pageMetadata.category);
            }
          }
        }
      });

      // Register discovered book candidates from this page
      for (const dl of downloadLinksOnPage) {
        const normDl = this.normalizeUrl(dl.href);
        if (!candidateUrlsSeen.has(normDl)) {
          candidateUrlsSeen.add(normDl);

          const candidateTitle = pageMetadata.title || MetadataExtractor.cleanTitle(dl.text) || MetadataExtractor.titleFromUrl(dl.href);

          const candidate: RawBookCandidate = {
            url: dl.href,
            sourceUrl,
            sourceDomain,
            anchorText: dl.text,
            contextTitle: candidateTitle,
            author: pageMetadata.author,
            category: current.category || pageMetadata.category,
            license: pageMetadata.license,
            formatHint: dl.format,
          };

          discoveredCandidates.push(candidate);
          if (cache) {
            await cache.addCandidate(candidate);
          }
        }
      }

      // Periodic cache save
      if (cache && pagesCrawledCount % 25 === 0) {
        await cache.saveVisitedPages();
        await cache.saveCandidates();
      }
    }

    if (cache) {
      await cache.saveVisitedPages();
      await cache.saveCandidates();
    }

    return discoveredCandidates;
  }

  private resolveUrl(href: string, baseUrl: string): string | null {
    try {
      if (href.startsWith('javascript:') || href.startsWith('mailto:') || href.startsWith('#') || href.startsWith('tel:')) {
        return null;
      }
      const resolved = new URL(href, baseUrl);
      if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') {
        return null;
      }
      return resolved.toString();
    } catch {
      return null;
    }
  }

  private extractDomain(url: string): string {
    try {
      return new URL(url).hostname;
    } catch {
      return '';
    }
  }

  private normalizeUrl(url: string): string {
    try {
      const parsed = new URL(url);
      parsed.hash = '';
      let res = parsed.toString();
      if (res.endsWith('/') && parsed.pathname !== '/') {
        res = res.slice(0, -1);
      }
      return res;
    } catch {
      return url;
    }
  }

  private detectDirectFormat(url: string, contentType: string): BookFormat | null {
    const cleanUrl = url.split('?')[0].split('#')[0].toLowerCase();
    if (cleanUrl.endsWith('.pdf') || contentType.includes('application/pdf')) return 'pdf';
    if (cleanUrl.endsWith('.epub') || contentType.includes('application/epub+zip')) return 'epub';
    if (cleanUrl.endsWith('.txt') || contentType.includes('text/plain')) return 'txt';
    if (cleanUrl.endsWith('.md') || cleanUrl.endsWith('.markdown')) return 'md';
    return null;
  }

  private isBookDownloadLink(url: string, text: string): boolean {
    const lowerUrl = url.toLowerCase();
    const lowerText = text.toLowerCase();

    // Gutenberg direct format endpoints
    if (/gutenberg\.org\/(?:cache\/epub\/\d+\/pg\d+\.(?:txt|epub)|ebooks\/\d+\.txt\.utf-8|files\/\d+\/\d+(?:-0)?\.txt)/i.test(lowerUrl)) {
      return true;
    }

    // Open Textbook Library direct format endpoints
    if (/open\.umn\.edu\/opentextbooks\/formats\/\d+/i.test(lowerUrl)) {
      return true;
    }

    const bookKeywords = /pdf|epub|plain text|download\s+book|download\s+textbook|read\s+pdf|get\s+book|digital\s+pdf|formats\/\d+|bitstream/i;
    const isDlUrl = /\/download\/|\/formats\/|\/bitstream\/|\/files\/|\/pdf\//i.test(lowerUrl);

    return (isDlUrl && bookKeywords.test(lowerText)) || (bookKeywords.test(lowerText) && !/presentation|slides|syllabus/i.test(lowerText));
  }

  private guessFormat(url: string, text: string): BookFormat {
    const combined = `${url} ${text}`.toLowerCase();
    if (combined.includes('epub')) return 'epub';
    if (combined.includes('txt') || combined.includes('text')) return 'txt';
    if (combined.includes('md') || combined.includes('markdown')) return 'md';
    return 'pdf'; // Default for downloadable academic resources
  }

  private isRelevantCrawlLink(url: string, text: string): boolean {
    const lowerUrl = url.toLowerCase();
    const lowerText = text.toLowerCase();

    // Reject noisy non-catalog endpoints
    const badPatterns = [
      '/login', '/signup', '/cart', '/checkout', '/search?',
      '/privacy', '/terms', '/contact', '/about', '/donate',
      '/facebook.com', '/twitter.com', '/linkedin.com', '/instagram.com',
      '/tag/', '/author/', '/feed', '.jpg', '.png', '.css', '.js'
    ];
    if (badPatterns.some((p) => lowerUrl.includes(p))) {
      return false;
    }

    // Accept catalog, index, categories, book detail pages, pagination, bookshelves
    const goodPatterns = [
      'page=', 'p=', 'offset=', '/book', '/textbook', '/catalog',
      '/subject', '/category', '/titles', '/collection', '/browse',
      '/oer', '/open-textbooks', '/library', '/ebooks', '/handle/',
      '/wiki/', 'bookshelf'
    ];

    if (goodPatterns.some((p) => lowerUrl.includes(p))) {
      return true;
    }

    // Accept pagination text
    if (/^\d+$/.test(text.trim()) || /next|previous|prev|more\s+books|browse/i.test(lowerText)) {
      return true;
    }

    // If depth is shallow, allow exploring internal path
    return true;
  }
}
