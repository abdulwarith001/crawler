import axios from 'axios';
import type { BookFormat, BookSourceAdapter, DiscoveryConfig, RawBookCandidate } from '../types.js';
import type { DiscoveryCacheManager } from '../cache/discoveryCache.js';

interface GutendexBook {
  id: number;
  title: string;
  authors?: Array<{ name: string; birth_year?: number; death_year?: number }>;
  subjects?: string[];
  bookshelves?: string[];
  languages?: string[];
  formats: Record<string, string>;
  download_count: number;
}

interface GutendexResponse {
  count: number;
  next: string | null;
  previous: string | null;
  results: GutendexBook[];
}

export class GutendexAdapter implements BookSourceAdapter {
  public readonly name = 'GutendexAdapter';

  public canHandle(sourceUrl: string): boolean {
    const lower = sourceUrl.toLowerCase();
    return lower.includes('gutendex.com') || (lower.includes('gutenberg.org') && lower.includes('api'));
  }

  public async discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void = console.log,
    cache?: DiscoveryCacheManager
  ): Promise<RawBookCandidate[]> {
    log(`[GutendexAdapter] ⚡ Fast API harvesting starting from: ${sourceUrl}`);

    const candidates: RawBookCandidate[] = [];
    const candidateUrlsSeen = new Set<string>();

    let nextUrl: string | null = sourceUrl;
    let pageCount = 0;

    while (nextUrl && pageCount < config.maxPages && candidates.length < config.maxBooks) {
      pageCount++;
      log(`[GutendexAdapter] Fetching page ${pageCount}: ${nextUrl}`);

      try {
        const response: any = await axios.get(nextUrl, {
          timeout: config.requestTimeoutMs,
          headers: { 'User-Agent': config.userAgent },
        });

        const data: GutendexResponse = response.data;
        if (!data || !Array.isArray(data.results)) break;

        for (const book of data.results) {
          // Extract preferred downloadable format (txt > epub > pdf > html)
          const download = this.selectBestFormat(book.formats);
          if (!download) continue;

          if (candidateUrlsSeen.has(download.url)) continue;
          candidateUrlsSeen.add(download.url);

          const author = book.authors && book.authors.length > 0 ? book.authors[0].name : undefined;
          const category = (book.subjects && book.subjects[0]) || (book.bookshelves && book.bookshelves[0]) || 'General';

          const candidate: RawBookCandidate = {
            url: download.url,
            sourceUrl,
            sourceDomain: 'gutenberg.org',
            contextTitle: book.title,
            author,
            category,
            formatHint: download.format,
            license: 'Public Domain',
          };

          candidates.push(candidate);
          if (cache) {
            await cache.addCandidate(candidate);
          }

          if (candidates.length >= config.maxBooks) break;
        }

        if (cache && pageCount % 5 === 0) {
          await cache.saveCandidates();
        }

        nextUrl = data.next;

        if (config.requestDelayMs > 0) {
          await new Promise((r) => setTimeout(r, config.requestDelayMs));
        }
      } catch (err: any) {
        log(`[GutendexAdapter] ⚠️ Error querying API "${nextUrl}": ${err.message}`);
        break;
      }
    }

    if (cache) {
      await cache.saveCandidates();
    }

    log(`[GutendexAdapter] ✅ Harvested ${candidates.length} candidate books across ${pageCount} API page(s).`);
    return candidates;
  }

  private selectBestFormat(formats: Record<string, string>): { url: string; format: BookFormat } | null {
    // 1. UTF-8 Plain Text
    for (const [mime, url] of Object.entries(formats)) {
      if (mime.includes('text/plain; charset=utf-8') || mime.includes('text/plain; charset=us-ascii')) {
        if (!url.endsWith('.zip')) {
          return { url, format: 'txt' };
        }
      }
    }

    // 2. EPUB
    for (const [mime, url] of Object.entries(formats)) {
      if (mime.includes('application/epub+zip')) {
        return { url, format: 'epub' };
      }
    }

    // 3. Fallback generic text
    for (const [mime, url] of Object.entries(formats)) {
      if (mime.includes('text/plain') && !url.endsWith('.zip')) {
        return { url, format: 'txt' };
      }
    }

    // 4. HTML
    for (const [mime, url] of Object.entries(formats)) {
      if (mime.includes('text/html') && !url.endsWith('.zip')) {
        return { url, format: 'html' };
      }
    }

    return null;
  }
}
