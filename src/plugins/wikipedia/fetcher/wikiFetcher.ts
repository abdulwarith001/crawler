import axios, { AxiosInstance } from 'axios';
import * as cheerio from 'cheerio';
import http from 'node:http';
import https from 'node:https';
import { WikiCrawlConfig } from '../config/wikiConfig.js';
import { NamespaceFilter } from '../filters/namespaceFilter.js';
import { WikiUrlNormalizer } from '../filters/wikiUrlNormalizer.js';
import { WikiArticle } from '../types/index.js';
import { IWikiFetcher } from './wikiFetcherInterface.js';

export class WikiFetcherError extends Error {
  constructor(message: string, public readonly statusCode?: number) {
    super(`[WikiFetcher] ${message}`);
    this.name = 'WikiFetcherError';
  }
}

/**
 * WikiFetcher Subsystem:
 * Downloads Wikipedia HTML articles and harvests raw uncleaned HTML, infobox HTML,
 * categories, references, revision IDs, and internal article links using Cheerio.
 */
export class WikiFetcher implements IWikiFetcher {
  private readonly client: AxiosInstance;
  private readonly namespaceFilter: NamespaceFilter;
  private readonly urlNormalizer: WikiUrlNormalizer;

  constructor(private readonly config: WikiCrawlConfig) {
    const httpAgent = new http.Agent({ keepAlive: true, maxSockets: 50 });
    const httpsAgent = new https.Agent({ keepAlive: true, maxSockets: 50 });

    this.client = axios.create({
      timeout: config.requestTimeoutMs,
      httpAgent,
      httpsAgent,
      headers: {
        'Accept-Encoding': 'gzip, deflate',
        'User-Agent': 'WikipediaCollector/1.0 (Generic Web Crawler Subsystem)',
      },
    });

    this.namespaceFilter = new NamespaceFilter();
    this.urlNormalizer = new WikiUrlNormalizer();
  }

  /**
   * Fetches a Wikipedia article page and extracts raw HTML and structural components.
   *
   * @param url Target article URL
   * @param depth Current crawl depth level
   * @returns WikiArticle object or null if failed/invalid
   */
  public async fetchArticle(url: string, depth: number): Promise<WikiArticle | null> {
    const canonicalUrl = this.urlNormalizer.normalize(url);
    if (!canonicalUrl) return null;

    let attempt = 0;
    while (attempt <= this.config.retryCount) {
      try {
        const response = await this.client.get(canonicalUrl);
        const rawHtml = response.data;
        if (typeof rawHtml !== 'string') return null;

        const $ = cheerio.load(rawHtml);

        // Extract Title
        const title =
          $('#firstHeading').text().trim() ||
          this.urlNormalizer.extractTitle(canonicalUrl);

        // Extract Raw Infobox HTML
        let infoboxHtml: string | undefined;
        const infoboxTable = $('table.infobox').first();
        if (infoboxTable.length > 0) {
          infoboxHtml = $.html(infoboxTable);
        }

        // Extract Categories
        const categories: string[] = [];
        $('#mw-normal-catlinks ul li a').each((_, el) => {
          const catName = $(el).text().trim();
          if (catName) categories.push(catName);
        });

        // Extract References (External URLs)
        const referencesSet = new Set<string>();
        $('.reflist a.external, ol.references a.external').each((_, el) => {
          const href = $(el).attr('href');
          if (href && href.startsWith('http')) {
            referencesSet.add(href);
          }
        });

        // Extract Internal Article Links (/wiki/*) strictly from body content
        const linksSet = new Set<string>();
        $(
          '#mw-content-text .mw-parser-output p a[href*="/wiki/"], #mw-content-text .mw-parser-output table.infobox a[href*="/wiki/"], #mw-content-text .mw-parser-output ul a[href*="/wiki/"], #mw-content-text .mw-parser-output ol a[href*="/wiki/"]'
        ).each((_, el) => {
          const href = $(el).attr('href');
          if (href) {
            const filterRes = this.namespaceFilter.isAllowed(href);
            if (filterRes.allowed) {
              const normalizedLink = this.urlNormalizer.normalize(href);
              if (normalizedLink) {
                linksSet.add(normalizedLink);
              }
            }
          }
        });

        // Extract Revision ID
        let revision: string | undefined;
        const revMatch =
          rawHtml.match(/"?wgRevisionId"?\s*[:=]\s*"?(\d+)"?/) ||
          rawHtml.match(/property="mw:revision"\s+content="(\d+)"/);
        if (revMatch) {
          revision = revMatch[1];
        }

        return {
          url: canonicalUrl,
          title,
          depth,
          html: rawHtml,
          infoboxHtml,
          categories,
          references: Array.from(referencesSet),
          links: Array.from(linksSet),
          revision,
          collectedAt: new Date().toISOString(),
        };
      } catch (err: any) {
        attempt++;
        if (attempt > this.config.retryCount) {
          return null; // Return null on non-recoverable error
        }
        await new Promise((res) => setTimeout(res, Math.pow(2, attempt) * 100));
      }
    }

    return null;
  }
}
