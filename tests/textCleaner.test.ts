import { describe, it, expect } from 'vitest';
import { TextCleaner } from '../src/corpus/textCleaner.js';

describe('TextCleaner', () => {
  const cleaner = new TextCleaner();

  it('should decode HTML entities accurately', () => {
    const raw = 'If x &lt; 10 &amp;&amp; y &gt; 5 &quot;hello&#39;';
    const cleaned = cleaner.clean(raw);
    expect(cleaned).toBe(`If x < 10 && y > 5 "hello'`);
  });

  it('should strip common web boilerplate sections', () => {
    const raw = `
      The Proxy object enables you to create a proxy for another object.

      Browser compatibility
      Widely available across all browsers since 2016.
    `;
    const cleaned = cleaner.clean(raw);
    expect(cleaned).toBe('The Proxy object enables you to create a proxy for another object.');
    expect(cleaned).not.toContain('Browser compatibility');
  });

  it('should collapse 3+ consecutive newlines to 2 and trim spaces', () => {
    const raw = 'Paragraph 1    with   extra  spaces.\n\n\n\n\nParagraph 2.';
    const cleaned = cleaner.clean(raw);
    expect(cleaned).toBe('Paragraph 1 with extra spaces.\n\nParagraph 2.');
  });
});
