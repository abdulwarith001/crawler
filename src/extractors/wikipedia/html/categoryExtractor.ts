import * as cheerio from 'cheerio';

/**
 * CategoryExtractor Subsystem:
 * Extracts category labels from #mw-normal-catlinks or .catlinks container.
 */
export class CategoryExtractor {
  /**
   * Extracts article categories from #mw-normal-catlinks or .catlinks container.
   *
   * @param $ Cheerio document instance
   * @returns Array of category names
   */
  public extractCategories($: cheerio.CheerioAPI): string[] {
    const categories: string[] = [];

    $('#mw-normal-catlinks ul li a, .catlinks ul li a').each((_, el) => {
      const catText = $(el).text().trim();
      if (catText && !categories.includes(catText)) {
        categories.push(catText);
      }
    });

    return categories;
  }
}
