import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { CodeBlockExtractor } from '../../../src/extractors/documentation/html/codeBlockExtractor.js';

describe('CodeBlockExtractor Subsystem', () => {
  const extractor = new CodeBlockExtractor();

  it('should extract code blocks with language badge attributes correctly', () => {
    const html = `
      <div class="article">
        <pre><code class="language-typescript">const x: number = 42;</code></pre>
        <pre class="highlight-bash"><code>npm run dev</code></pre>
      </div>
    `;

    const $ = cheerio.load(html);
    const blocks = extractor.extractCodeBlocks($);

    expect(blocks).toHaveLength(2);
    expect(blocks[0].language).toBe('typescript');
    expect(blocks[0].code).toBe('const x: number = 42;');
    expect(blocks[0].html).toContain('<pre><code class="language-typescript">const x: number = 42;</code></pre>');

    expect(blocks[1].language).toBe('bash');
    expect(blocks[1].code).toBe('npm run dev');
  });

  it('should fallback to text language if no class attributes exist', () => {
    const html = '<pre><code>plain code snippet</code></pre>';
    const $ = cheerio.load(html);
    const blocks = extractor.extractCodeBlocks($);

    expect(blocks).toHaveLength(1);
    expect(blocks[0].language).toBe('text');
    expect(blocks[0].code).toBe('plain code snippet');
  });
});
