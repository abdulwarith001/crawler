import axios, { AxiosInstance, AxiosError } from 'axios';
import { FetchResult } from '../types/index.js';

export interface FetcherOptions {
  timeout?: number;
  maxRetries?: number;
  retryDelayMs?: number;
  userAgent?: string;
}

export interface IFetcher {
  fetch(url: string): Promise<FetchResult>;
}

/**
 * AxiosFetcher responsibility:
 * Single responsibility of performing HTTP GET requests, following redirects,
 * handling network errors, and retrying transient failures using exponential backoff.
 */
export class AxiosFetcher implements IFetcher {
  private client: AxiosInstance;
  private timeout: number;
  private maxRetries: number;
  private retryDelayMs: number;

  constructor(options: FetcherOptions = {}) {
    this.timeout = options.timeout ?? 10000;
    this.maxRetries = options.maxRetries ?? 3;
    this.retryDelayMs = options.retryDelayMs ?? 500;

    this.client = axios.create({
      timeout: this.timeout,
      maxRedirects: 5,
      validateStatus: (status) => status >= 200 && status < 400,
      headers: {
        'User-Agent': options.userAgent ?? 'GenericWebCrawler/1.0 (+https://github.com/generic-crawler)',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
      },
    });
  }

  /**
   * Fetches an HTML web page at targetUrl with retry backoff for transient failures.
   */
  async fetch(url: string): Promise<FetchResult> {
    let attempt = 0;

    while (attempt <= this.maxRetries) {
      try {
        const response = await this.client.get(url);

        // Convert Axios headers into simple key-value object
        const headers: Record<string, string> = {};
        for (const [key, value] of Object.entries(response.headers)) {
          if (typeof value === 'string') {
            headers[key.toLowerCase()] = value;
          } else if (Array.isArray(value)) {
            headers[key.toLowerCase()] = value.join(', ');
          }
        }

        const contentType = headers['content-type'] || '';
        const isHtml = contentType.includes('text/html') || contentType.includes('application/xhtml+xml') || contentType === '';

        return {
          url: response.request?.res?.responseUrl || url, // Captured final redirected URL if available
          status: response.status,
          headers,
          html: isHtml && typeof response.data === 'string' ? response.data : null,
        };
      } catch (err: unknown) {
        attempt++;
        const isAxiosErr = axios.isAxiosError(err);
        const status = isAxiosErr && err.response ? err.response.status : 0;
        const errorMessage = (isAxiosErr && err.message) ? err.message : (err instanceof Error ? err.message : (typeof err === 'object' && err !== null && 'message' in err ? String((err as any).message) : String(err)));


        // Determine if failure is non-transient (e.g. 400 Bad Request, 404 Not Found, 403 Forbidden)
        const isClientError = status >= 400 && status < 500;

        if (isClientError || attempt > this.maxRetries) {
          const responseHeaders: Record<string, string> = {};
          if (isAxiosErr && err.response?.headers) {
            for (const [k, v] of Object.entries(err.response.headers)) {
              if (typeof v === 'string') responseHeaders[k.toLowerCase()] = v;
            }
          }

          return {
            url,
            status,
            headers: responseHeaders,
            html: null,
            error: errorMessage,
          };
        }

        // Exponential backoff for transient errors (5xx server errors, timeouts, network glitches)
        const backoffMs = this.retryDelayMs * Math.pow(2, attempt - 1);
        await this.sleep(backoffMs);
      }
    }

    return {
      url,
      status: 0,
      headers: {},
      html: null,
      error: 'Max retries exceeded',
    };
  }

  private sleep(ms: number): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }
}
