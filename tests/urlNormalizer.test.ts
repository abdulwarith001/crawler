import { describe, it, expect } from 'vitest';
import { URLNormalizer } from '../src/parser/urlNormalizer.js';

describe('URLNormalizer', () => {
  const base = 'https://example.com/blog/posts/';

  it('should resolve absolute URLs', () => {
    const result = URLNormalizer.normalize('https://example.com/about', base);
    expect(result).toBe('https://example.com/about');
  });

  it('should resolve relative root paths', () => {
    const result = URLNormalizer.normalize('/about', base);
    expect(result).toBe('https://example.com/about');
  });

  it('should resolve relative subpaths', () => {
    const result = URLNormalizer.normalize('post-1', base);
    expect(result).toBe('https://example.com/blog/posts/post-1');
  });

  it('should resolve dot relative paths (../)', () => {
    const result = URLNormalizer.normalize('../contact', base);
    expect(result).toBe('https://example.com/blog/contact');
  });

  it('should strip hash fragments', () => {
    const result = URLNormalizer.normalize('https://example.com/about#team-section', base);
    expect(result).toBe('https://example.com/about');
  });

  it('should normalize trailing slashes on non-root paths', () => {
    const withSlash = URLNormalizer.normalize('https://example.com/about/', base);
    const withoutSlash = URLNormalizer.normalize('https://example.com/about', base);
    expect(withSlash).toBe(withoutSlash);
    expect(withSlash).toBe('https://example.com/about');
  });

  it('should preserve trailing slash on domain root', () => {
    const result = URLNormalizer.normalize('https://example.com/', base);
    expect(result).toBe('https://example.com/');
  });

  it('should lowercase protocol and hostname', () => {
    const result = URLNormalizer.normalize('HTTP://EXAMPLE.COM/AboutPage', base);
    expect(result).toBe('http://example.com/AboutPage'); // path casing preserved, host lowercased
  });

  it('should reject unsupported protocols like mailto:, tel:, javascript:', () => {
    expect(URLNormalizer.normalize('mailto:admin@example.com', base)).toBeNull();
    expect(URLNormalizer.normalize('javascript:void(0)', base)).toBeNull();
    expect(URLNormalizer.normalize('tel:+123456789', base)).toBeNull();
  });

  it('should reject empty or hash-only inputs', () => {
    expect(URLNormalizer.normalize('', base)).toBeNull();
    expect(URLNormalizer.normalize('#', base)).toBeNull();
    expect(URLNormalizer.normalize('#top', base)).toBeNull();
  });

  it('should correctly evaluate same domain match', () => {
    expect(URLNormalizer.isSameDomain('https://example.com/about', 'https://example.com')).toBe(true);
    expect(URLNormalizer.isSameDomain('https://sub.example.com/about', 'https://example.com')).toBe(false);
    expect(URLNormalizer.isSameDomain('https://other.com/about', 'https://example.com')).toBe(false);
  });
});
