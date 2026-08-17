import { describe, it, expect } from 'vitest';
import { HtmlArticleParser } from '../../../src/extractors/devdocs/parsers/htmlArticleParser.js';

describe('HtmlArticleParser', () => {
  const parser = new HtmlArticleParser();

  it('should parse HTML into clean markdown with code blocks and headers', () => {
    const html = `
      <h1>useState</h1>
      <p>useState is a React Hook that lets you add state to a component.</p>
      <pre><code class="language-tsx">const [count, setCount] = useState(0);</code></pre>
      <h2>Parameters</h2>
      <table>
        <tr><th>Name</th><th>Type</th></tr>
        <tr><td>initialState</td><td>any</td></tr>
      </table>
      <blockquote class="_note">Call useState at the top level of your component.</blockquote>
    `;

    const article = parser.parse('react', 'hooks/useState', html, 'useState Hook', 'hook');

    expect(article.slug).toBe('react');
    expect(article.path).toBe('hooks/useState');
    expect(article.title).toBe('useState');
    expect(article.headings).toContain('useState');
    expect(article.headings).toContain('Parameters');
    expect(article.codeBlocks).toHaveLength(1);
    expect(article.codeBlocks[0].language).toBe('tsx');
    expect(article.codeBlocks[0].code).toBe('const [count, setCount] = useState(0);');
    expect(article.tables).toHaveLength(1);
    expect(article.tables[0]).toContain('| Name | Type |');
    expect(article.callouts).toContain('Call useState at the top level of your component.');
    expect(article.markdown).toContain('```tsx');
    expect(article.tokenEstimate).toBeGreaterThan(0);
  });
});
