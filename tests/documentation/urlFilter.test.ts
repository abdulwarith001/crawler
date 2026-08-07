import { describe, it, expect } from 'vitest';
import { UrlNormalizer } from '../../src/plugins/documentation/filters/urlNormalizer.js';
import { AssetFilter } from '../../src/plugins/documentation/filters/assetFilter.js';
import { ScopeFilter } from '../../src/plugins/documentation/filters/scopeFilter.js';
import { SearchFilter } from '../../src/plugins/documentation/filters/searchFilter.js';
import { LanguageFilter } from '../../src/plugins/documentation/filters/languageFilter.js';
import { CompositeUrlFilter } from '../../src/plugins/documentation/filters/compositeUrlFilter.js';
import { DocConfigLoader } from '../../src/plugins/documentation/config/docConfigLoader.js';

describe('UrlNormalizer', () => {
  const normalizer = new UrlNormalizer();

  it('should strip hash fragments and resolve relative URLs', () => {
    expect(normalizer.normalize('/learn/thinking-in-react#step-1', 'https://react.dev')).toBe('https://react.dev/learn/thinking-in-react');
    expect(normalizer.normalize('https://react.dev/reference#api', 'https://react.dev')).toBe('https://react.dev/reference');
  });

  it('should return null for javascript: or mailto: links', () => {
    expect(normalizer.normalize('javascript:void(0)')).toBeNull();
    expect(normalizer.normalize('mailto:info@react.dev')).toBeNull();
  });
});

describe('AssetFilter', () => {
  const filter = new AssetFilter(['pdf', 'png', 'zip', 'css', 'js']);

  it('should reject non-HTML asset URLs', () => {
    expect(filter.shouldKeep('https://react.dev/assets/diagram.pdf').allowed).toBe(false);
    expect(filter.shouldKeep('https://react.dev/logo.png').allowed).toBe(false);
    expect(filter.shouldKeep('https://react.dev/app.css').allowed).toBe(false);
  });

  it('should allow clean documentation URLs', () => {
    expect(filter.shouldKeep('https://react.dev/learn').allowed).toBe(true);
    expect(filter.shouldKeep('https://react.dev/reference/react/useState').allowed).toBe(true);
  });
});

describe('ScopeFilter', () => {
  it('should enforce same-domain scoping', () => {
    const filter = new ScopeFilter(true, false);

    expect(filter.shouldKeep('https://react.dev/learn', 'https://react.dev').allowed).toBe(true);
    expect(filter.shouldKeep('https://twitter.com/react', 'https://react.dev').allowed).toBe(false);
  });

  it('should enforce path prefix scoping when enabled', () => {
    const filter = new ScopeFilter(true, true);

    expect(filter.shouldKeep('https://nextjs.org/docs/getting-started', 'https://nextjs.org/docs').allowed).toBe(true);
    expect(filter.shouldKeep('https://nextjs.org/blog/release-v14', 'https://nextjs.org/docs').allowed).toBe(false);
  });
});

describe('SearchFilter', () => {
  const filter = new SearchFilter(['/search', '/login', '/auth']);

  it('should reject utility and search query URLs', () => {
    expect(filter.shouldKeep('https://react.dev/search?q=hooks').allowed).toBe(false);
    expect(filter.shouldKeep('https://react.dev/login').allowed).toBe(false);
  });

  it('should allow documentation URLs', () => {
    expect(filter.shouldKeep('https://react.dev/learn').allowed).toBe(true);
  });
});

describe('LanguageFilter', () => {
  const filter = new LanguageFilter();

  it('should reject non-English locale documentation routes', () => {
    expect(filter.shouldKeep('https://fastapi.tiangolo.com/zh/tutorial/bigger-applications/').allowed).toBe(false);
    expect(filter.shouldKeep('https://developer.mozilla.org/de/docs/Web/CSS').allowed).toBe(false);
    expect(filter.shouldKeep('https://developer.mozilla.org/fr/docs/Web/JavaScript').allowed).toBe(false);
    expect(filter.shouldKeep('https://developer.mozilla.org/es/docs/Web/HTML').allowed).toBe(false);
    expect(filter.shouldKeep('https://developer.mozilla.org/ja/docs/Web/API').allowed).toBe(false);
    expect(filter.shouldKeep('https://developer.mozilla.org/ru/docs/Web/CSS').allowed).toBe(false);
    expect(filter.shouldKeep('https://python.org/zh-hans/3/').allowed).toBe(false);
    expect(filter.shouldKeep('https://docs.docker.com/pt-br/get-started/').allowed).toBe(false);
    expect(filter.shouldKeep('https://nextjs.org/docs/es-mx/getting-started').allowed).toBe(false);
  });

  it('should allow English documentation routes', () => {
    expect(filter.shouldKeep('https://developer.mozilla.org/en-US/docs/Web/JavaScript').allowed).toBe(true);
    expect(filter.shouldKeep('https://fastapi.tiangolo.com/tutorial/bigger-applications/').allowed).toBe(true);
    expect(filter.shouldKeep('https://react.dev/learn').allowed).toBe(true);
  });
});

describe('CompositeUrlFilter', () => {
  const config = new DocConfigLoader().load({ seedUrl: 'https://react.dev' });
  const composite = new CompositeUrlFilter(config);

  it('should normalize and filter discovered links', () => {
    const res1 = composite.normalizeAndFilter('/learn#intro', 'https://react.dev');
    expect(res1.allowed).toBe(true);
    expect(res1.normalizedUrl).toBe('https://react.dev/learn');

    const res2 = composite.normalizeAndFilter('https://twitter.com/react', 'https://react.dev');
    expect(res2.allowed).toBe(false);

    const res3 = composite.normalizeAndFilter('https://fastapi.tiangolo.com/zh/advanced/', 'https://fastapi.tiangolo.com');
    expect(res3.allowed).toBe(false);
  });
});
