import { describe, it, expect } from 'vitest';
import { DocumentFormatter } from '../src/corpus/documentFormatter.js';

describe('DocumentFormatter', () => {
  const formatter = new DocumentFormatter();

  it('should format structured JSON records into natural text training blocks', () => {
    const record = {
      title: 'Proxy Constructor',
      tags: ['javascript', 'proxy'],
      content: 'The Proxy constructor creates Proxy objects that wrap another object and intercept operations.',
      url: 'https://developer.mozilla.org', // Should be ignored
      parent_id: 'proxy-constructor', // Should be ignored
    };

    const formatted = formatter.formatDocument(record);

    expect(formatted).not.toBeNull();
    expect(formatted).toContain('Title: Proxy Constructor');
    expect(formatted).toContain('Tags:\njavascript\nproxy');
    expect(formatted).toContain('Content:\nThe Proxy constructor creates Proxy objects');
    expect(formatted).toContain('==================================================');
    expect(formatted).not.toContain('parent_id');
    expect(formatted).not.toContain('https://developer.mozilla.org');
  });

  it('should return null for empty or non-informative content', () => {
    const record = { title: 'Empty Page', content: 'Too short' };
    expect(formatter.formatDocument(record)).toBeNull();
  });
});
