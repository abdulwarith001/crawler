import { z } from 'zod';
import type { CheerioAPI } from 'cheerio';
import { Plugin } from './plugin.js';
import { CrawledPage } from '../types/index.js';

export const BookSchema = z.object({
  title: z.string().min(1),
  price: z.string().min(1),
  rating: z.string(),
  availability: z.string(),
  upc: z.string(),
  url: z.string().url(),
});

export type BookData = z.infer<typeof BookSchema>;

/**
 * BookPlugin responsibility:
 * Extracts book product specifications from e-commerce bookstore detail pages.
 */
export class BookPlugin implements Plugin<BookData> {
  readonly name = 'BookPlugin';

  canExtract(page: CrawledPage, $: CheerioAPI): boolean {
    if (page.status !== 200 || !page.html) return false;
    // Matches book product detail pages
    return (page.url.includes('/catalogue/') && !page.url.includes('/category/')) || $('.product_main').length > 0;
  }

  extract(page: CrawledPage, $: CheerioAPI): BookData | null {
    const title = $('.product_main h1').first().text().trim() || $('title').text().replace('| Books to Scrape - Sandbox', '').trim();
    const price = $('.price_color').first().text().trim();

    // Rating CSS class (e.g. "star-rating Three")
    const ratingClass = $('.star-rating').attr('class') || '';
    const ratingMatch = ratingClass.match(/star-rating\s+(\w+)/);
    const rating = ratingMatch ? ratingMatch[1] : 'Unknown';

    const availability = $('.availability').first().text().replace(/\s+/g, ' ').trim();
    const upc = $('th:contains("UPC") + td').text().trim();

    if (!title || !price) {
      return null;
    }

    return {
      title,
      price,
      rating,
      availability,
      upc,
      url: page.url,
    };
  }
}
