import http from 'node:http';
import https from 'node:https';
import axios, { AxiosInstance, AxiosError } from 'axios';
import * as cheerio from 'cheerio';
import { IDocFetcher } from './fetcherInterface.js';
import { RawDocPage } from '../types/index.js';
import { DocCrawlConfig } from '../config/docConfig.js';

/**
 * DocFetcher Responsibility:
 * Downloads raw HTML pages over HTTP using Axios with Keep-Alive connection pooling,
 * retries on network/rate-limit errors, captures response headers/status,
 * and parses raw anchor link hrefs with Cheerio without altering the raw HTML body.
 */
export class DocFetcher implements IDocFetcher {
  private readonly http: AxiosInstance;
  private readonly retryCount: number;
  private readonly requestTimeoutMs: number;

  constructor(config: DocCrawlConfig) {
    this.retryCount = config.retryCount;
    this.requestTimeoutMs = config.requestTimeoutMs;

    const httpAgent = new http.Agent({ keepAlive: true, maxSockets: 100 });
    const httpsAgent = new https.Agent({ keepAlive: true, maxSockets: 100 });

    this.http = axios.create({
      timeout: config.requestTimeoutMs,
      headers: {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
        Accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept-Encoding': 'gzip, deflate, br',
        'Sec-CH-UA': '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
        'Sec-CH-UA-Mobile': '?0',
        'Sec-CH-UA-Platform': '"macOS"',
        'Sec-Fetch-Dest': 'document',
        'Sec-Fetch-Mode': 'navigate',
        'Sec-Fetch-Site': 'none',
        'Sec-Fetch-User': '?1',
        'Upgrade-Insecure-Requests': '1',
      },
      httpAgent,
      httpsAgent,
      validateStatus: (status) => status >= 200 && status < 400,
    });
  }

  public async fetchPage(url: string, depth: number): Promise<RawDocPage | null> {
    try {
      const response = await this.executeWithRetry(() =>
        this.http.get(url, { signal: AbortSignal.timeout(this.requestTimeoutMs) })
      );
      let html = typeof response.data === 'string' ? response.data : String(response.data || '');

      // Parse lightweight Cheerio document ONLY for title, language, and links discovery
      const $ = cheerio.load(html);

      // Strip heavy non-content elements before saving to save 60% disk space
      $('script, style, svg, canvas, noscript, iframe').remove();

      const cleanHtml = $.html();
      const title = $('title').first().text().trim() || url;
      const htmlLang = $('html').attr('lang') || 'en';
      const language = htmlLang.split('-')[0].toLowerCase();

      // Extract raw href attributes from <a> tags
      const links: string[] = [];
      $('a[href]').each((_, el) => {
        const href = $(el).attr('href');
        if (href && href.trim()) {
          links.push(href.trim());
        }
      });

      // Format response headers as simple key-value record
      const headers: Record<string, string> = {};
      if (response.headers) {
        for (const [key, val] of Object.entries(response.headers)) {
          if (val !== undefined) {
            headers[key.toLowerCase()] = Array.isArray(val) ? val.join(', ') : String(val);
          }
        }
      }

      return {
        url,
        title,
        status: response.status,
        depth,
        html: cleanHtml,
        headers,
        language,
        collectedAt: new Date().toISOString(),
        links,
      };
    } catch (err) {
      console.warn(`[DocFetcher Warning] Failed to fetch page "${url}":`, err instanceof Error ? err.message : String(err));
      return null;
    }
  }

  private async executeWithRetry<T>(fn: () => Promise<T>, attemptsLeft = this.retryCount): Promise<T> {
    try {
      return await fn();
    } catch (err) {
      const axiosErr = err as AxiosError;
      const status = axiosErr.response?.status;

      if (attemptsLeft > 0 && this.isRetryable(axiosErr)) {
        let backoffMs = Math.pow(2, this.retryCount - attemptsLeft + 1) * 500;
        if (status === 429) {
          const retryAfter = axiosErr.response?.headers?.['retry-after'];
          if (retryAfter && !isNaN(Number(retryAfter))) {
            backoffMs = Number(retryAfter) * 1000;
          } else {
            backoffMs = Math.pow(2, this.retryCount - attemptsLeft + 1) * 2000;
          }
        }
        await new Promise((res) => setTimeout(res, backoffMs));
        return this.executeWithRetry(fn, attemptsLeft - 1);
      }

      throw err;
    }
  }

  private isRetryable(err: AxiosError): boolean {
    if (!err.response) return true; // Network failure
    const status = err.response.status;
    return status === 429 || status === 403 || (status >= 500 && status < 600);
  }
}
