import { IFetcher } from './fetcher.js';

interface Rule {
  path: string;
  allow: boolean;
}

interface RobotsRules {
  disallows: string[];
  allows: string[];
}

export interface IRobotsParser {
  isAllowed(url: string, userAgent?: string): Promise<boolean>;
}

/**
 * RobotsParser responsibility:
 * Fetch, parse, cache, and evaluate robots.txt rules according to web crawling politeness standards.
 */
export class RobotsParser implements IRobotsParser {
  private cache = new Map<string, RobotsRules>();
  private pendingFetches = new Map<string, Promise<RobotsRules>>();

  constructor(private fetcher: IFetcher) {}

  /**
   * Evaluates if a given URL is allowed to be crawled based on domain robots.txt rules.
   *
   * @param url Target URL
   * @param userAgent User agent string to match rules against
   */
  async isAllowed(url: string, userAgent = '*'): Promise<boolean> {
    try {
      const parsedUrl = new URL(url);
      const origin = parsedUrl.origin;
      const pathname = parsedUrl.pathname || '/';

      const rules = await this.getRulesForOrigin(origin);

      // Check explicit Allow rules first (Allow rules override broader Disallow rules)
      for (const allowPath of rules.allows) {
        if (this.matchesPath(pathname, allowPath)) {
          return true;
        }
      }

      // Check Disallow rules
      for (const disallowPath of rules.disallows) {
        if (this.matchesPath(pathname, disallowPath)) {
          return false;
        }
      }

      return true;
    } catch {
      // If URL parsing fails, default to allowing
      return true;
    }
  }

  private async getRulesForOrigin(origin: string): Promise<RobotsRules> {
    if (this.cache.has(origin)) {
      return this.cache.get(origin)!;
    }

    // Deduplicate parallel fetches for the same origin
    if (this.pendingFetches.has(origin)) {
      return this.pendingFetches.get(origin)!;
    }

    const fetchPromise = this.fetchAndParse(origin);
    this.pendingFetches.set(origin, fetchPromise);

    try {
      const rules = await fetchPromise;
      this.cache.set(origin, rules);
      return rules;
    } finally {
      this.pendingFetches.delete(origin);
    }
  }

  private async fetchAndParse(origin: string): Promise<RobotsRules> {
    const defaultRules: RobotsRules = { disallows: [], allows: [] };
    const robotsUrl = `${origin}/robots.txt`;

    const result = await this.fetcher.fetch(robotsUrl);
    if (result.status !== 200 || !result.html) {
      return defaultRules;
    }

    return this.parseRobotsTxt(result.html);
  }

  /**
   * Simple parser for robots.txt content (focusing on global * and generic rules)
   */
  private parseRobotsTxt(content: string): RobotsRules {
    const lines = content.split(/\r?\n/);
    const disallows: string[] = [];
    const allows: string[] = [];

    let isTargetUserAgent = false;

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;

      const [key, ...valParts] = trimmed.split(':');
      if (!key || valParts.length === 0) continue;

      const field = key.trim().toLowerCase();
      const value = valParts.join(':').trim();

      if (field === 'user-agent') {
        isTargetUserAgent = value === '*' || value.toLowerCase().includes('genericwebcrawler');
      } else if (isTargetUserAgent) {
        if (field === 'disallow' && value.length > 0) {
          disallows.push(value);
        } else if (field === 'allow' && value.length > 0) {
          allows.push(value);
        }
      }
    }

    return { disallows, allows };
  }

  private matchesPath(pathname: string, rulePath: string): boolean {
    if (!rulePath) return false;
    return pathname.startsWith(rulePath);
  }
}
