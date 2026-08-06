import { describe, it, expect } from 'vitest';
import { CodeExtractor } from '../../../src/extractors/stackoverflow/classification/codeExtractor.js';

describe('CodeExtractor Subsystem', () => {
  const extractor = new CodeExtractor();

  it('should extract code blocks and inline code snippets correctly', () => {
    const html = `
      <p>Use <code>npm install</code> to install dependencies.</p>
      <pre class="lang-js"><code>const x = 10;
console.log(x);</code></pre>
    `;

    const blocks = extractor.extractCodeBlocks(html);

    expect(blocks).toHaveLength(2);

    expect(blocks[0].isInline).toBe(false);
    expect(blocks[0].language).toBe('js');
    expect(blocks[0].code).toContain('const x = 10;');

    expect(blocks[1].isInline).toBe(true);
    expect(blocks[1].code).toBe('npm install');
  });
});
