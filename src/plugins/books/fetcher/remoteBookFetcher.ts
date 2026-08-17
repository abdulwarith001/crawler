import axios from 'axios';
import * as crypto from 'node:crypto';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import pLimit from 'p-limit';
import type { BookFormat, BookSourceMetadata, BooksConfig } from '../types/index.js';

export interface RemoteFetchResult {
  url: string;
  success: boolean;
  rawPath?: string;
  metaPath?: string;
  metadata?: BookSourceMetadata;
  error?: string;
}

export class RemoteBookFetcher {
  private config: BooksConfig;

  constructor(config: BooksConfig) {
    this.config = config;
  }

  async fetchAll(log: (msg: string) => void = console.log): Promise<RemoteFetchResult[]> {
    if (!this.config.remoteLinks || this.config.remoteLinks.length === 0) {
      return [];
    }

    const outputDir = path.join(this.config.outputDir, 'remote');
    await fs.mkdir(outputDir, { recursive: true });

    // Flatten remoteLinks into discrete download items with volume provenance
    interface FetchItem {
      url: string;
      bundleInfo?: BookSourceMetadata['bundleInfo'];
    }

    const itemsToFetch: FetchItem[] = [];

    for (const entry of this.config.remoteLinks) {
      if (typeof entry === 'string') {
        itemsToFetch.push({ url: entry });
      } else {
        const bundleId = 'bundle_' + crypto.createHash('sha256').update(entry.title).digest('hex').slice(0, 12);
        const totalVolumes = entry.volumes.length;

        entry.volumes.forEach((vol, idx) => {
          const url = typeof vol === 'string' ? vol : vol.url;
          const volumeLabel = typeof vol === 'object' && vol.title ? vol.title : `Volume ${idx + 1}`;
          itemsToFetch.push({
            url,
            bundleInfo: {
              bundleId,
              masterTitle: entry.title,
              author: entry.author,
              volumeIndex: idx + 1,
              volumeLabel,
              totalVolumes,
            },
          });
        });
      }
    }

    const limit = pLimit(this.config.concurrency);
    const results: RemoteFetchResult[] = [];

    const tasks = itemsToFetch.map((item, idx) =>
      limit(async () => {
        if (this.config.requestDelayMs > 0 && idx > 0) {
          await new Promise((r) => setTimeout(r, this.config.requestDelayMs));
        }

        const logLabel = item.bundleInfo
          ? `[Multi-Volume: ${item.bundleInfo.masterTitle} (${item.bundleInfo.volumeLabel}/${item.bundleInfo.totalVolumes})]`
          : '';
        log(`[RemoteBookFetcher] Downloading: ${item.url} ${logLabel}`);

        const result = await this.fetchSingle(item.url, outputDir, item.bundleInfo);
        if (result.success) {
          log(`[RemoteBookFetcher] ✅ Saved "${result.metadata?.originalFileName}" (${result.metadata?.fileSizeBytes.toLocaleString()} bytes)`);
        } else {
          log(`[RemoteBookFetcher] ❌ Failed to fetch "${item.url}": ${result.error}`);
        }
        results.push(result);
        return result;
      })
    );

    await Promise.all(tasks);
    return results;
  }

  async fetchSingle(
    url: string,
    outputDir: string,
    bundleInfo?: BookSourceMetadata['bundleInfo']
  ): Promise<RemoteFetchResult> {
    let attempts = 0;
    const maxRetries = this.config.retryCount;

    while (attempts <= maxRetries) {
      try {
        const response = await axios.get(url, {
          responseType: 'arraybuffer',
          timeout: this.config.requestTimeoutMs,
          headers: {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) PretrainingCorpusCrawler/1.0',
          },
          maxRedirects: 5,
        });

        const buffer = Buffer.from(response.data);
        const rawSha256 = crypto.createHash('sha256').update(buffer).digest('hex');
        const format = this.detectFormat(url, response.headers['content-type'] as string | undefined);
        const originalFileName = this.extractFileName(url, format);

        const safePrefix = rawSha256.slice(0, 12);
        const rawFileName = `${safePrefix}_${originalFileName}`;
        const rawPath = path.join(outputDir, rawFileName);
        const metaPath = path.join(outputDir, `${rawFileName}.meta.json`);

        // Check if cleaner hint is warranted (e.g. Gutenberg provenance)
        const isGutenberg = url.toLowerCase().includes('gutenberg.org');

        const metadata: BookSourceMetadata = {
          sourceType: 'remote',
          sourceUrl: url,
          retrievedAt: new Date().toISOString(),
          rawSha256,
          fileSizeBytes: buffer.length,
          format,
          originalFileName,
          cleanerHint: isGutenberg ? 'gutenberg' : undefined,
          bundleInfo,
          license: isGutenberg
            ? { name: 'Project Gutenberg License / Public Domain', url: 'https://www.gutenberg.org/license' }
            : undefined,
        };

        await fs.writeFile(rawPath, buffer);
        await fs.writeFile(metaPath, JSON.stringify(metadata, null, 2), 'utf-8');

        return {
          url,
          success: true,
          rawPath,
          metaPath,
          metadata,
        };
      } catch (err: any) {
        attempts++;
        if (attempts > maxRetries) {
          return {
            url,
            success: false,
            error: err.message || String(err),
          };
        }
        const backoffMs = Math.min(1000 * Math.pow(2, attempts), 10000);
        await new Promise((r) => setTimeout(r, backoffMs));
      }
    }

    return {
      url,
      success: false,
      error: 'Max retries exceeded',
    };
  }

  private detectFormat(url: string, contentType?: string): BookFormat {
    const cleanUrl = url.split('?')[0].toLowerCase();

    if (cleanUrl.endsWith('.txt')) return 'txt';
    if (cleanUrl.endsWith('.epub')) return 'epub';
    if (cleanUrl.endsWith('.html') || cleanUrl.endsWith('.htm')) return 'html';
    if (cleanUrl.endsWith('.md')) return 'md';
    if (cleanUrl.endsWith('.pdf')) return 'pdf';

    if (contentType) {
      const ct = contentType.toLowerCase();
      if (ct.includes('application/epub+zip')) return 'epub';
      if (ct.includes('application/pdf')) return 'pdf';
      if (ct.includes('text/html')) return 'html';
      if (ct.includes('text/markdown')) return 'md';
      if (ct.includes('text/plain')) return 'txt';
    }

    return 'txt';
  }

  private extractFileName(url: string, format: BookFormat): string {
    try {
      const pathname = new URL(url).pathname;
      const basename = path.basename(pathname);
      if (basename && basename.length > 0 && !basename.endsWith('/')) {
        const sanitized = basename.replace(/[^a-zA-Z0-9._-]/g, '_');
        if (sanitized.includes('.')) return sanitized;
        return `${sanitized}.${format}`;
      }
    } catch {}

    return `book_${Date.now()}.${format}`;
  }
}
