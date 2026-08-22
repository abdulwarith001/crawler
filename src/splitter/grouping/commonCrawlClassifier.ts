/**
 * Two-tier URL Entity Classifier for Common Crawl.
 * 
 * Prevents over-clustering on multi-tenant blogging/hosting platforms
 * (e.g. medium.com, github.io, substack.com, wordpress.com) while grouping
 * related pages on standalone technical domains.
 */

// Known multi-tenant hosting, developer documentation, and blogging platforms
const MULTI_TENANT_PLATFORMS = new Set([
  // Developer & Cloud Project Hosting
  'github.io',
  'gitlab.io',
  'pages.dev',
  'vercel.app',
  'netlify.app',
  'bitbucket.io',
  'sourceforge.net',
  'render.com',
  'onrender.com',
  'fly.dev',
  'deno.dev',

  // Tech Publishing & Community Platforms
  'medium.com',
  'substack.com',
  'wordpress.com',
  'hashnode.dev',
  'hashnode.com',
  'dev.to',
  'blogspot.com',
  'ghost.io',
  'mirror.xyz',
  'tumblr.com',
  'wixsite.com',
  'weebly.com',

  // Documentation & Knowledge Bases
  'gitbook.io',
  'gitbook.com',
  'readthedocs.io',
  'notion.site',
  'notion.so',
  'typedoc.org',

  // AI, Data & Tech Communities
  'huggingface.co',
  'kaggle.com',
  'observablehq.com',
  'replit.app',
  'replit.dev',
  'qiita.com',
  'zenn.dev',
]);

/**
 * Extracts a normalized two-tier entity group key from a URL.
 */
export function extractCommonCrawlGroupKey(rawUrl: string, fallbackId: string): string {
  if (!rawUrl || typeof rawUrl !== 'string') {
    return fallbackId;
  }

  try {
    const parsed = new URL(rawUrl);
    const hostname = parsed.hostname.toLowerCase().replace(/^www\./, '');
    const pathname = parsed.pathname.replace(/^\/+|\/+$/g, '');
    const segments = pathname.split('/').filter(Boolean);

    // 1. Check if hostname ends with any multi-tenant platform
    for (const platform of MULTI_TENANT_PLATFORMS) {
      if (hostname === platform || hostname.endsWith(`.${platform}`)) {
        // Multi-tenant: group by hostname + first path segment (or username/repo)
        if (hostname.endsWith(`.${platform}`) && hostname !== platform) {
          // e.g. user.github.io/repo -> group by user.github.io or user.github.io/repo
          const subRepo = segments.length > 0 ? `${hostname}/${segments[0]}` : hostname;
          return `cc:platform:${subRepo}`;
        }
        // e.g. medium.com/@author or medium.com/publication
        if (segments.length > 0) {
          return `cc:platform:${hostname}/${segments[0]}`;
        }
        return `cc:platform:${hostname}`;
      }
    }

    // 2. Standard standalone technical domain
    // Group by hostname + root path segment (e.g. engineering.fb.com/data-infra)
    if (segments.length > 0) {
      return `cc:domain:${hostname}/${segments[0]}`;
    }
    return `cc:domain:${hostname}`;
  } catch {
    // If URL parsing fails, extract simple domain-like pattern or fallback
    const match = rawUrl.match(/https?:\/\/([^\/\s]+)/i);
    if (match) {
      return `cc:raw:${match[1].toLowerCase()}`;
    }
    return fallbackId;
  }
}
