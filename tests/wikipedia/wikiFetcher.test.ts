import { describe, it, expect, vi } from 'vitest';
import { WikiFetcher } from '../../src/plugins/wikipedia/fetcher/wikiFetcher.js';
import { WikiConfigLoader } from '../../src/plugins/wikipedia/config/wikiConfigLoader.js';

describe('WikiFetcher Subsystem', () => {
  const configLoader = new WikiConfigLoader();
  const config = configLoader.load({ seeds: ['Artificial intelligence'] });

  it('should instantiate WikiFetcher correctly', () => {
    const fetcher = new WikiFetcher(config);
    expect(fetcher).toBeDefined();
  });

  it('should harvest raw HTML, infobox, categories, references, and internal article links', async () => {
    const fetcher = new WikiFetcher(config);

    const mockHtml = `
      <!DOCTYPE html>
      <html>
      <head>
        <title>Artificial intelligence - Wikipedia</title>
        <script>var wgRevisionId = 987654321;</script>
      </head>
      <body>
        <h1 id="firstHeading">Artificial intelligence</h1>
        <div id="bodyContent">
          <div id="mw-content-text">
            <div class="mw-parser-output">
              <table class="infobox">
                <tr><th>Field</th><td>Computer Science</td></tr>
              </table>
              <p>
                AI is demonstrated by machines. See <a href="/wiki/Machine_learning">Machine learning</a>
                and <a href="/wiki/Category:Computer_science">Category</a> (should be filtered out).
              </p>
            </div>
          </div>
          <div class="reflist">
            <a class="external" href="https://example.com/paper1">Ref Paper 1</a>
          </div>
          <div id="mw-normal-catlinks">
            <ul>
              <li><a href="/wiki/Category:Artificial_intelligence">Artificial intelligence</a></li>
              <li><a href="/wiki/Category:Computer_science">Computer science</a></li>
            </ul>
          </div>
        </div>
      </body>
      </html>
    `;

    vi.spyOn((fetcher as any).client, 'get').mockResolvedValueOnce({ data: mockHtml });

    const article = await fetcher.fetchArticle('https://en.wikipedia.org/wiki/Artificial_intelligence', 0);
    expect(article).not.toBeNull();
    expect(article?.title).toBe('Artificial intelligence');
    expect(article?.depth).toBe(0);
    expect(article?.html).toContain('AI is demonstrated by machines');
    expect(article?.infoboxHtml).toContain('Computer Science');
    expect(article?.categories).toEqual(['Artificial intelligence', 'Computer science']);
    expect(article?.references).toEqual(['https://example.com/paper1']);
    expect(article?.links).toEqual(['https://en.wikipedia.org/wiki/Machine_learning']);
    expect(article?.revision).toBe('987654321');
  });
});
