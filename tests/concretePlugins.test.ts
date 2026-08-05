import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { BookPlugin } from '../src/plugins/bookPlugin.js';
import { GeneratorPlugin } from '../src/plugins/generatorPlugin.js';
import { ArticlePlugin } from '../src/plugins/articlePlugin.js';
import { CrawledPage } from '../src/types/index.js';

describe('Concrete Plugins', () => {
  describe('BookPlugin', () => {
    const plugin = new BookPlugin();
    const bookPage: CrawledPage = {
      url: 'https://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html',
      parent: null,
      depth: 1,
      status: 200,
      title: 'A Light in the Attic | Books to Scrape',
      html: `
        <html>
          <body>
            <div class="product_main">
              <h1>A Light in the Attic</h1>
              <p class="price_color">£51.77</p>
              <p class="star-rating Three"></p>
              <p class="instock availability">In stock (22 available)</p>
            </div>
            <table class="table table-striped">
              <tr><th>UPC</th><td>a897fe39b1053632</td></tr>
            </table>
          </body>
        </html>
      `,
      links: [],
      crawledAt: new Date().toISOString(),
    };

    it('should route matching catalog book URLs', () => {
      const $book = cheerio.load(bookPage.html!);
      expect(plugin.canExtract(bookPage, $book)).toBe(true);

      const categoryPage = { ...bookPage, url: 'https://books.toscrape.com/category/books_1/index.html', html: '<html><body>Category listing</body></html>' };
      const $cat = cheerio.load(categoryPage.html);
      expect(plugin.canExtract(categoryPage, $cat)).toBe(false);
    });



    it('should extract structured book details', () => {
      const $ = cheerio.load(bookPage.html!);
      const data = plugin.extract(bookPage, $);

      expect(data).toEqual({
        title: 'A Light in the Attic',
        price: '£51.77',
        rating: 'Three',
        availability: 'In stock (22 available)',
        upc: 'a897fe39b1053632',
        url: bookPage.url,
      });
    });
  });

  describe('GeneratorPlugin', () => {
    const plugin = new GeneratorPlugin();
    const generatorPage: CrawledPage = {
      url: 'https://www.sumecfirman.com/product/ECO5900E',
      parent: null,
      depth: 1,
      status: 200,
      title: 'ECO5900E | SUMEC FIRMAN',
      html: `
        <html>
          <head><meta property="og:site_name" content="SUMEC FIRMAN" /></head>
          <body>
            <h1 class="product-title">ECO5900E Generator</h1>
            <p>Runs on Petrol fuel with 3.5KW power capacity.</p>
          </body>
        </html>
      `,
      links: [],
      crawledAt: new Date().toISOString(),
    };

    it('should extract generator brand, model, type, fuel, and power', () => {
      const $ = cheerio.load(generatorPage.html!);
      const data = plugin.extract(generatorPage, $);

      expect(data).toEqual({
        brand: 'SUMEC FIRMAN',
        model: 'ECO5900E Generator',
        type: 'product',
        fuel: 'Petrol',
        power: '3.5KW',
        url: generatorPage.url,
      });
    });

  });

  describe('ArticlePlugin (Dev Blog)', () => {
    const plugin = new ArticlePlugin();
    const blogPage: CrawledPage = {
      url: 'https://dev.to/user/building-a-web-crawler-in-typescript-101',
      parent: null,
      depth: 1,
      status: 200,
      title: 'Building a Web Crawler in TypeScript',
      html: `
        <html>
          <body>
            <article>
              <h1>Building a Web Crawler in TypeScript</h1>
              <span class="author">Alex Mercer</span>
              <time datetime="2026-08-04">August 4, 2026</time>
              <div class="post-content">
                In this post we build an extensible web crawler using TypeScript, Axios, and Cheerio...
              </div>
              <a class="tag">#typescript</a>
              <a class="tag">#webscraping</a>
            </article>
          </body>
        </html>
      `,
      links: [],
      crawledAt: new Date().toISOString(),
    };

    it('should route dev blog articles', () => {
      const $blog = cheerio.load(blogPage.html!);
      expect(plugin.canExtract(blogPage, $blog)).toBe(true);

      const nonBlogPage = { ...blogPage, url: 'https://example.com/about', html: '<html><body>About Us</body></html>' };
      const $nonBlog = cheerio.load(nonBlogPage.html);
      expect(plugin.canExtract(nonBlogPage, $nonBlog)).toBe(false);
    });

    it('should extract title, author, published date, content, and tags', () => {
      const $ = cheerio.load(blogPage.html!);
      const data = plugin.extract(blogPage, $);

      expect(data?.title).toBe('Building a Web Crawler in TypeScript');
      expect(data?.author).toBe('Alex Mercer');
      expect(data?.publishedAt).toBe('2026-08-04');

      expect(data?.content).toContain('extensible web crawler using TypeScript');
      expect(data?.tags).toEqual(['typescript', 'webscraping']);

    });
  });
});
