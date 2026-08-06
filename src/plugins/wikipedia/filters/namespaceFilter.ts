export const FORBIDDEN_WIKI_NAMESPACES = [
  'talk:',
  'special:',
  'category:',
  'category_talk:',
  'template:',
  'template_talk:',
  'user:',
  'user_talk:',
  'media:',
  'file:',
  'file_talk:',
  'portal:',
  'portal_talk:',
  'wikipedia:',
  'wikipedia_talk:',
  'help:',
  'help_talk:',
  'draft:',
  'draft_talk:',
  'mediawiki:',
  'mediawiki_talk:',
  'module:',
  'module_talk:',
];

export interface FilterResult {
  allowed: boolean;
  reason?: string;
}

/**
 * NamespaceFilter Subsystem:
 * Enforces Wikipedia namespace filtering rules to ensure only main article namespace pages are crawled.
 */
export class NamespaceFilter {
  constructor(private readonly targetHost: string = 'en.wikipedia.org') {}

  /**
   * Checks if a URL or title slug belongs to an allowed main article namespace.
   *
   * @param url Absolute or relative Wikipedia URL string
   * @returns FilterResult indicating whether the URL is allowed
   */
  public isAllowed(url: string): FilterResult {
    try {
      // Decode URI components to handle encoded namespace prefixes (e.g. Category%3A)
      const decoded = decodeURIComponent(url).toLowerCase();

      // Check if URL is an internal Wikipedia article path (/wiki/)
      if (!decoded.includes('/wiki/') && !url.startsWith('https://')) {
        return { allowed: false, reason: 'Not a valid Wikipedia article path' };
      }

      // Enforce host match for absolute URLs (e.g. block af.wikipedia.org, de.wikipedia.org)
      if (url.startsWith('http://') || url.startsWith('https://')) {
        const u = new URL(url);
        if (this.targetHost && u.hostname.toLowerCase() !== this.targetHost.toLowerCase()) {
          return { allowed: false, reason: `Host mismatch: "${u.hostname}" vs "${this.targetHost}"` };
        }
      }

      // Extract path segment after /wiki/
      const wikiPath = decoded.split('/wiki/')[1] || '';

      // Ignore Main_Page
      if (wikiPath === 'main_page' || wikiPath === '') {
        return { allowed: false, reason: 'Excluding Wikipedia Main Page' };
      }

      // Check for forbidden namespace prefixes
      for (const prefix of FORBIDDEN_WIKI_NAMESPACES) {
        if (wikiPath.startsWith(prefix)) {
          return { allowed: false, reason: `Forbidden Wikipedia namespace: "${prefix}"` };
        }
      }

      // Check for non-article action URL parameters (e.g. history, edit)
      if (decoded.includes('action=history') || decoded.includes('action=edit') || decoded.includes('diff=')) {
        return { allowed: false, reason: 'Action/History query parameter detected' };
      }

      return { allowed: true };
    } catch {
      return { allowed: false, reason: 'URL parsing failed' };
    }
  }
}
