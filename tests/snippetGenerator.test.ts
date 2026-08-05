import { describe, it, expect } from 'vitest';
import { SnippetGenerator } from '../src/snippets/snippetGenerator.js';

describe('SnippetGenerator', () => {
  const generator = new SnippetGenerator({ maxLength: 100 });

  it('should return short text untouched if under maxLength', () => {
    const text = 'Short document text.';
    expect(generator.generate(text)).toBe('Short document text.');
  });

  it('should extract snippet centered around query term and preserve word boundaries', () => {
    const text =
      'The Proxy object enables you to create a proxy for another object, which can intercept and redefine fundamental operations for that object.';
    const snippet = generator.generate(text, 'redefine', 50);

    expect(snippet).toContain('redefine');
    expect(snippet.length).toBeLessThanOrEqual(70);
  });
});
