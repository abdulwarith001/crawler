import axios from 'axios';
import * as cheerio from 'cheerio';
import type { BookSourceAdapter, DiscoveryConfig, RawBookCandidate } from '../types.js';
import type { DiscoveryCacheManager } from '../cache/discoveryCache.js';
import { MetadataExtractor } from '../extractor/metadataExtractor.js';

export class StandardEbooksAdapter implements BookSourceAdapter {
  public readonly name = 'StandardEbooksAdapter';

  public canHandle(sourceUrl: string): boolean {
    const lower = sourceUrl.toLowerCase();
    return lower.includes('standardebooks.org');
  }

  public async discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void = console.log,
    cache?: DiscoveryCacheManager
  ): Promise<RawBookCandidate[]> {
    log(`[StandardEbooksAdapter] ⚡ High-typography catalog discovery: ${sourceUrl}`);

    const candidates: RawBookCandidate[] = [];
    const feedUrl = sourceUrl.includes('opds') ? sourceUrl : 'https://standardebooks.org/opds/all';

    try {
      const response = await axios.get(feedUrl, {
        timeout: config.requestTimeoutMs,
        headers: { 'User-Agent': config.userAgent },
      });

      const xml = response.data;
      if (typeof xml !== 'string') return candidates;

      const $ = cheerio.load(xml, { xmlMode: true });

      $('entry').each((_, entry) => {
        if (candidates.length >= config.maxBooks) return;

        const title = $(entry).find('title').text().trim();
        const author = $(entry).find('author name').text().trim();
        const category = $(entry).find('category').attr('term') || 'Classics';

        // Find direct epub download link
        let downloadUrl = '';
        $(entry).find('link').each((__, link) => {
          const type = $(link).attr('type') || '';
          const href = $(link).attr('href') || '';
          if (type.includes('application/epub+zip') && href.endsWith('.epub')) {
            downloadUrl = href.startsWith('http') ? href : `https://standardebooks.org${href}`;
          }
        });

        if (downloadUrl && title) {
          const candidate: RawBookCandidate = {
            url: downloadUrl,
            sourceUrl: feedUrl,
            sourceDomain: 'standardebooks.org',
            contextTitle: MetadataExtractor.cleanTitle(title),
            author: author || undefined,
            category,
            formatHint: 'epub',
            license: 'Public Domain',
          };

          candidates.push(candidate);
          if (cache) {
            cache.addCandidate(candidate);
          }
        }
      });

      if (cache) {
        await cache.saveCandidates();
      }

      log(`[StandardEbooksAdapter] ✅ Discovered ${candidates.length} masterwork EPUBs from Standard Ebooks.`);
    } catch (err: any) {
      log(`[StandardEbooksAdapter] ⚠️ Error querying Standard Ebooks feed: ${err.message}`);
    }

    return candidates;
  }
}
