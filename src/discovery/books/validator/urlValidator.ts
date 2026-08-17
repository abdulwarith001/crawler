import axios, { type AxiosResponse } from 'axios';
import type { BookFormat, DiscoveryConfig, RawBookCandidate } from '../types.js';

export interface ValidationResult {
  valid: boolean;
  canonicalUrl?: string;
  format?: BookFormat;
  contentType?: string;
  fileSizeBytes?: number;
  rejectReason?: string;
}

export class UrlValidator {
  private config: DiscoveryConfig;

  constructor(config: DiscoveryConfig) {
    this.config = config;
  }

  /**
   * Validates a candidate book URL by checking HTTP status, headers, and content properties.
   */
  async validate(candidate: RawBookCandidate): Promise<ValidationResult> {
    const targetUrl = candidate.url;

    // Reject obvious non-book file extensions
    if (this.isNonBookExtension(targetUrl)) {
      return { valid: false, rejectReason: 'Non-book file extension' };
    }

    try {
      // 1. Try HEAD request first for fast header check
      let response: AxiosResponse<any> | null = null;
      try {
        response = await axios.head(targetUrl, {
          timeout: this.config.requestTimeoutMs,
          headers: { 'User-Agent': this.config.userAgent },
          maxRedirects: 5,
          validateStatus: (status) => status >= 200 && status < 400,
        });
      } catch {
        // Some servers reject HEAD requests; fallback to Range GET
        response = await axios.get(targetUrl, {
          timeout: this.config.requestTimeoutMs,
          headers: {
            'User-Agent': this.config.userAgent,
            Range: 'bytes=0-4096',
          },
          maxRedirects: 5,
          responseType: 'arraybuffer',
          validateStatus: (status) => (status >= 200 && status < 300) || status === 206,
        });
      }

      if (!response) {
        return { valid: false, rejectReason: 'No HTTP response received' };
      }

      // Determine canonical URL after redirects
      const canonicalUrl = response.request?.res?.responseUrl || targetUrl;

      // Extract Content-Type
      const rawContentType = String(response.headers['content-type'] || '').toLowerCase().trim();
      const contentType = rawContentType.split(';')[0].trim();

      // Extract Content-Length
      const contentLengthHeader = response.headers['content-length'];
      let fileSizeBytes = contentLengthHeader !== undefined ? parseInt(String(contentLengthHeader), 10) : undefined;

      // If Content-Range was returned for a range request, parse the full size
      const contentRange = response.headers['content-range'];
      if (contentRange && typeof contentRange === 'string') {
        const match = contentRange.match(/\/(\d+)$/);
        if (match) {
          fileSizeBytes = parseInt(match[1], 10);
        }
      }

      // Detect book format
      const format = this.detectFormat(canonicalUrl, contentType, candidate.formatHint);
      if (!format) {
        return { valid: false, rejectReason: `Unsupported content type: "${contentType}"` };
      }

      if (!this.config.allowedFormats.includes(format)) {
        return { valid: false, rejectReason: `Format "${format}" not in allowedFormats` };
      }

      // Check minimum file size if known
      if (fileSizeBytes !== undefined && fileSizeBytes > 0 && fileSizeBytes < this.config.minFileSizeBytes) {
        return { valid: false, rejectReason: `File size too small (${fileSizeBytes} bytes < ${this.config.minFileSizeBytes} bytes)` };
      }

      // Check for HTML error or login pages masquerading as book files
      if (format === 'html') {
        if (this.isHtmlNavigationOrError(canonicalUrl)) {
          return { valid: false, rejectReason: 'HTML navigation or login page' };
        }
      }

      return {
        valid: true,
        canonicalUrl,
        format,
        contentType,
        fileSizeBytes,
      };
    } catch (err: any) {
      return {
        valid: false,
        rejectReason: err.message || 'HTTP request failed',
      };
    }
  }

  private detectFormat(
    url: string,
    contentType: string,
    formatHint?: BookFormat
  ): BookFormat | null {
    const cleanUrl = url.split('?')[0].split('#')[0].toLowerCase();

    // 1. Content-Type matching
    if (contentType.includes('application/pdf') || contentType.includes('application/x-pdf')) {
      return 'pdf';
    }
    if (contentType.includes('application/epub+zip')) {
      return 'epub';
    }
    if (contentType.includes('text/plain')) {
      return 'txt';
    }
    if (contentType.includes('text/markdown') || contentType.includes('text/x-markdown')) {
      return 'md';
    }
    if (contentType.includes('text/html') || contentType.includes('application/xhtml+xml')) {
      // If URL explicitly ends with .pdf / .epub / .txt, server might be misconfigured or returning HTML login
      if (cleanUrl.endsWith('.pdf')) return 'pdf';
      if (cleanUrl.endsWith('.epub')) return 'epub';
      if (cleanUrl.endsWith('.txt')) return 'txt';
      if (cleanUrl.endsWith('.md')) return 'md';
      return 'html';
    }

    // 2. URL Extension matching
    if (cleanUrl.endsWith('.pdf')) return 'pdf';
    if (cleanUrl.endsWith('.epub')) return 'epub';
    if (cleanUrl.endsWith('.txt')) return 'txt';
    if (cleanUrl.endsWith('.md') || cleanUrl.endsWith('.markdown')) return 'md';
    if (cleanUrl.endsWith('.html') || cleanUrl.endsWith('.htm')) return 'html';

    // 3. Fallback to format hint
    if (formatHint) return formatHint;

    return null;
  }

  private isNonBookExtension(url: string): boolean {
    const cleanUrl = url.split('?')[0].split('#')[0].toLowerCase();
    const nonBookExts = [
      '.jpg', '.jpeg', '.png', '.gif', '.svg', '.webp', '.ico',
      '.mp3', '.mp4', '.wav', '.avi', '.mov', '.webm',
      '.css', '.js', '.ts', '.json', '.xml', '.rss',
      '.zip', '.tar', '.gz', '.bz2', '.7z', '.exe', '.dmg',
      '.pptx', '.ppt', '.docx', '.doc', '.xlsx', '.xls'
    ];
    return nonBookExts.some((ext) => cleanUrl.endsWith(ext));
  }

  private isHtmlNavigationOrError(url: string): boolean {
    const lower = url.toLowerCase();
    const badPatterns = [
      '/login', '/signin', '/auth', '/signup', '/register',
      '/cart', '/checkout', '/search?', '/privacy', '/terms',
      '/contact', '/about-us', '/cookies', '/404', '/error'
    ];
    return badPatterns.some((pat) => lower.includes(pat));
  }
}
