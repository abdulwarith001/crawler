import { UrlFilter, UrlFilterResult } from './interfaces.js';

/**
 * ScopeFilter Responsibility:
 * Enforces same-domain scoping and optional sub-path prefix scoping.
 */
export class ScopeFilter implements UrlFilter {
  readonly name = 'ScopeFilter';

  constructor(
    private readonly sameDomainOnly: boolean = true,
    private readonly scopedPathOnly: boolean = false
  ) {}

  shouldKeep(url: string, seedUrl: string): UrlFilterResult {
    try {
      const target = new URL(url);
      const seed = new URL(seedUrl);

      // 1. Same domain check
      if (this.sameDomainOnly && target.hostname.toLowerCase() !== seed.hostname.toLowerCase()) {
        return {
          allowed: false,
          reason: `External domain "${target.hostname}" does not match seed domain "${seed.hostname}"`,
        };
      }

      // 2. Scoped path prefix check
      if (this.scopedPathOnly) {
        const seedPathPrefix = seed.pathname.replace(/\/$/, '');
        if (seedPathPrefix && !target.pathname.startsWith(seedPathPrefix)) {
          return {
            allowed: false,
            reason: `Target path "${target.pathname}" does not start with scoped seed prefix "${seedPathPrefix}"`,
          };
        }
      }

      return { allowed: true };
    } catch {
      return { allowed: false, reason: 'Invalid URL for scope check' };
    }
  }
}
