import { UrlFilter, UrlFilterResult } from './interfaces.js';

/**
 * LanguageFilter Subsystem:
 * Enforces English-only documentation URL routes.
 * Rejects non-English language locale path segments (e.g. /zh/, /de/, /fr/, /es/, /ja/, /ru/, /ko/, /pt/, /it/).
 */
export class LanguageFilter implements UrlFilter {
  readonly name = 'LanguageFilter';

  private readonly allowedEnglishLocales = new Set([
    'en',
    'en-us',
    'en-gb',
    'en-ca',
    'en-au',
    'en-nz',
    'en-ie',
  ]);

  private readonly explicitNonEnglishLocales = new Set([
    'zh',
    'zh-cn',
    'zh-tw',
    'zh-hans',
    'zh-hant',
    'de',
    'fr',
    'es',
    'ja',
    'ru',
    'pt',
    'pt-br',
    'ko',
    'it',
    'tr',
    'nl',
    'vi',
    'ar',
    'hi',
    'id',
    'pl',
    'ro',
    'sv',
    'th',
    'uk',
    'cs',
    'hu',
    'fi',
    'da',
    'el',
    'he',
    'fa',
    'fa-ir',
    'bn',
    'bg',
    'ca',
    'hr',
    'sr',
    'sl',
    'et',
    'lv',
    'lt',
    'sk',
    'fil',
    'ms',
    'sw',
    'tl',
  ]);

  shouldKeep(url: string): UrlFilterResult {
    try {
      const parsed = new URL(url);
      const segments = parsed.pathname.toLowerCase().split('/').filter(Boolean);

      // Check first 2 path segments for locale patterns (e.g. /de/docs, /zh/tutorial, /docs/fr/guide)
      for (const segment of segments.slice(0, 2)) {
        if (this.allowedEnglishLocales.has(segment)) {
          continue;
        }

        if (this.explicitNonEnglishLocales.has(segment)) {
          return {
            allowed: false,
            reason: `URL contains non-English locale segment "${segment}"`,
          };
        }

        // Match explicit ISO language codes (e.g. /fr/, /de/, /zh-cn/, /es-es/)
        const langCode = segment.split(/[-_]/)[0];
        if (this.explicitNonEnglishLocales.has(langCode)) {
          return {
            allowed: false,
            reason: `URL contains non-English ISO locale segment "${segment}"`,
          };
        }
      }

      return { allowed: true };
    } catch {
      return { allowed: false, reason: 'Invalid URL string for language check' };
    }
  }
}
