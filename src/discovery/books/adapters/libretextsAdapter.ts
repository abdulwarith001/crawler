import axios from 'axios';
import * as cheerio from 'cheerio';
import type { BookSourceAdapter, DiscoveryConfig, RawBookCandidate } from '../types.js';
import type { DiscoveryCacheManager } from '../cache/discoveryCache.js';
import { MetadataExtractor } from '../extractor/metadataExtractor.js';

export class LibreTextsAdapter implements BookSourceAdapter {
  public readonly name = 'LibreTextsAdapter';

  private libraries = [
    'math.libretexts.org',
    'phys.libretexts.org',
    'chem.libretexts.org',
    'bio.libretexts.org',
    'eng.libretexts.org',
    'stats.libretexts.org',
    'biz.libretexts.org',
    'med.libretexts.org',
    'socialsci.libretexts.org',
    'human.libretexts.org',
  ];

  public canHandle(sourceUrl: string): boolean {
    const lower = sourceUrl.toLowerCase();
    return lower.includes('libretexts.org');
  }

  public async discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void = console.log,
    cache?: DiscoveryCacheManager
  ): Promise<RawBookCandidate[]> {
    log(`[LibreTextsAdapter] ⚡ LibreTexts open textbook network discovery: ${sourceUrl}`);

    const candidates: RawBookCandidate[] = [];
    const candidateUrlsSeen = new Set<string>();

    const targetSubdomains = sourceUrl.includes('commons.libretexts.org')
      ? this.libraries.map((l) => `https://${l}/Bookshelves`)
      : [sourceUrl];

    for (const libUrl of targetSubdomains) {
      if (candidates.length >= config.maxBooks) break;

      log(`[LibreTextsAdapter] Crawling library bookshelf: ${libUrl}`);
      try {
        const response = await axios.get(libUrl, {
          timeout: config.requestTimeoutMs,
          headers: { 'User-Agent': config.userAgent },
          maxRedirects: 5,
        });

        const html = response.data;
        if (typeof html !== 'string') continue;

        const $ = cheerio.load(html);
        const domain = new URL(libUrl).hostname;

        $('a[href]').each((_, el) => {
          const href = $(el).attr('href');
          const titleText = $(el).text().trim();
          if (!href) return;

          // Check if link points to a textbook page or direct PDF / export
          const isTextbook = href.includes('/Bookshelves/') || href.includes('/Courses/') || href.endsWith('.pdf');
          if (!isTextbook) return;

          let resolved = href;
          try {
            resolved = new URL(href, libUrl).toString();
          } catch {
            return;
          }

          if (candidateUrlsSeen.has(resolved)) return;
          candidateUrlsSeen.add(resolved);

          const isDirectPdf = resolved.toLowerCase().endsWith('.pdf');
          const cleanTitle = MetadataExtractor.cleanTitle(titleText || $(el).attr('title') || 'LibreTexts Book');

          if (cleanTitle.length >= 4 && !cleanTitle.includes('Skip to') && !cleanTitle.includes('Sign in')) {
            const candidate: RawBookCandidate = {
              url: resolved,
              sourceUrl: libUrl,
              sourceDomain: domain,
              contextTitle: cleanTitle,
              category: domain.split('.')[0].toUpperCase() + ' Textbook',
              formatHint: isDirectPdf ? 'pdf' : 'html',
              license: 'CC BY-NC-SA 3.0',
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
      } catch (err: any) {
        log(`[LibreTextsAdapter] ⚠️ Error crawling "${libUrl}": ${err.message}`);
      }
    }

    log(`[LibreTextsAdapter] ✅ Discovered ${candidates.length} open textbook candidates across LibreTexts.`);
    return candidates;
  }
}
