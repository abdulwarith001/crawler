import * as fs from 'node:fs/promises';
import type { DiscoveredBook, RawBookCandidate } from '../types.js';

export class DiscoveryDeduplicator {
  private existingUrls = new Set<string>();

  /**
   * Initializes deduplicator with existing book configuration if available.
   */
  async loadExistingConfig(configPath?: string): Promise<number> {
    const candidate = configPath || 'config/json/books.json';
    const candidatePaths = [
      candidate,
      candidate.includes('config/json/') ? candidate.replace('config/json/', 'config/') : candidate.replace('config/', 'config/json/'),
    ];

    let raw: string | null = null;
    for (const p of candidatePaths) {
      try {
        raw = await fs.readFile(p, 'utf-8');
        break;
      } catch {
        // try next
      }
    }

    if (raw === null) {
      return this.existingUrls.size;
    }

    try {
      const parsed = JSON.parse(raw);
      const links = parsed.remoteLinks || [];

      for (const entry of links) {
        if (typeof entry === 'string') {
          this.existingUrls.add(this.normalizeUrl(entry));
        } else if (typeof entry === 'object' && Array.isArray(entry.volumes)) {
          for (const vol of entry.volumes) {
            const vUrl = typeof vol === 'string' ? vol : vol.url;
            if (vUrl) {
              this.existingUrls.add(this.normalizeUrl(vUrl));
            }
          }
        }
      }
    } catch {
      // Configuration file may not exist yet
    }

    return this.existingUrls.size;
  }

  /**
   * Adds URLs manually to the existing set (e.g. for testing).
   */
  addExistingUrl(url: string): void {
    this.existingUrls.add(this.normalizeUrl(url));
  }

  /**
   * Checks whether a URL is already present in the existing dataset.
   */
  isDuplicate(url: string): boolean {
    return this.existingUrls.has(this.normalizeUrl(url));
  }

  /**
   * Normalizes a URL for robust canonical deduplication.
   */
  normalizeUrl(rawUrl: string): string {
    try {
      const parsed = new URL(rawUrl);
      parsed.protocol = parsed.protocol.toLowerCase();
      parsed.hostname = parsed.hostname.toLowerCase();

      // Canonical Gutenberg ID normalization (handles /files/123/ vs /cache/epub/123/)
      const gbMatch = rawUrl.match(/gutenberg\.org\/(?:cache\/epub|files|ebooks)\/(\d+)/i);
      if (gbMatch) {
        return `gutenberg:ebook:${gbMatch[1]}`;
      }

      // Remove tracking query parameters
      const trackingParams = ['utm_source', 'utm_medium', 'utm_campaign', 'utm_term', 'utm_content', 'ref', 'source'];
      for (const p of trackingParams) {
        parsed.searchParams.delete(p);
      }

      // Remove fragment
      parsed.hash = '';

      let normalized = parsed.toString();
      if (normalized.endsWith('/') && parsed.pathname !== '/') {
        normalized = normalized.slice(0, -1);
      }
      return normalized;
    } catch {
      return rawUrl.trim().toLowerCase();
    }
  }

  /**
   * Filters candidate list to only unique, non-duplicate books.
   */
  filterUniqueBooks(books: DiscoveredBook[]): { newBooks: DiscoveredBook[]; duplicateCount: number } {
    const seenInRun = new Set<string>();
    const seenTitles = new Set<string>();
    const newBooks: DiscoveredBook[] = [];
    let duplicateCount = 0;

    for (const book of books) {
      // Filter out obvious non-book endpoints
      if (
        book.url.includes('/vpat.pdf') ||
        book.url === 'https://sedgewick.io/' ||
        book.url.includes('/store/product/') ||
        book.url.includes('/versions/edition-')
      ) {
        duplicateCount++;
        continue;
      }

      const normUrl = this.normalizeUrl(book.url);
      const normTitle = book.title.toLowerCase().replace(/[^a-z0-9]/g, '');

      if (this.existingUrls.has(normUrl) || seenInRun.has(normUrl)) {
        duplicateCount++;
        continue;
      }

      // If title is identical within the same domain, treat as duplicate edition
      const domainTitleKey = `${book.sourceDomain}:${normTitle}`;
      if (seenTitles.has(domainTitleKey) && normTitle.length > 5) {
        duplicateCount++;
        continue;
      }

      seenInRun.add(normUrl);
      seenTitles.add(domainTitleKey);
      newBooks.push(book);
    }

    return { newBooks, duplicateCount };
  }
}
