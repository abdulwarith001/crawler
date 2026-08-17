import axios, { AxiosInstance } from 'axios';
import { DevDocsManifestEntry, DevDocsManifestEntrySchema } from '../types/index.js';

export interface IDevDocsClient {
  fetchManifest(): Promise<DevDocsManifestEntry[]>;
  fetchIndex(slug: string): Promise<{ entries?: Array<{ name: string; path: string; type: string }> }>;
  fetchDatabase(slug: string): Promise<Record<string, string>>;
}

export class DevDocsClient implements IDevDocsClient {
  private readonly http: AxiosInstance;
  private cachedManifest: DevDocsManifestEntry[] | null = null;

  constructor(timeoutMs = 30000) {
    this.http = axios.create({
      timeout: timeoutMs,
      headers: {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)',
        Accept: 'application/json, text/plain, */*',
        Referer: 'https://devdocs.io/',
      },
    });
  }

  /**
   * Fetches global manifest of all available documentation sets.
   */
  public async fetchManifest(): Promise<DevDocsManifestEntry[]> {
    if (this.cachedManifest) {
      return this.cachedManifest;
    }

    const url = 'https://devdocs.io/docs.json';
    const res = await this.http.get(url);

    if (Array.isArray(res.data)) {
      this.cachedManifest = res.data.map((item) => DevDocsManifestEntrySchema.parse(item));
      return this.cachedManifest;
    }

    throw new Error(`Unexpected manifest response format from ${url}`);
  }

  /**
   * Fetches the index/TOC metadata for a specific slug.
   */
  public async fetchIndex(slug: string): Promise<{ entries?: Array<{ name: string; path: string; type: string }> }> {
    const url = `https://documents.devdocs.io/${slug}/index.json`;
    let attempts = 0;
    while (attempts < 3) {
      try {
        attempts++;
        const res = await this.http.get(url);
        return res.data || {};
      } catch (err) {
        if (attempts >= 3) throw err;
        await new Promise((r) => setTimeout(r, 1500));
      }
    }
    return {};
  }

  /**
   * Fetches the full database of HTML articles for a specific slug.
   */
  public async fetchDatabase(slug: string): Promise<Record<string, string>> {
    const url = `https://documents.devdocs.io/${slug}/db.json`;
    let attempts = 0;
    while (attempts < 3) {
      try {
        attempts++;
        const res = await this.http.get(url);
        if (typeof res.data === 'object' && res.data !== null) {
          return res.data as Record<string, string>;
        }
        throw new Error(`Invalid db.json payload for slug "${slug}"`);
      } catch (err) {
        if (attempts >= 3) throw err;
        await new Promise((r) => setTimeout(r, 1500));
      }
    }
    throw new Error(`Failed to fetch database for "${slug}" after 3 attempts`);
  }
}
