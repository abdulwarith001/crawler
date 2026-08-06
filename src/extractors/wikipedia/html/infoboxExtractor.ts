import * as cheerio from 'cheerio';
import { WikiInfobox } from '../types/index.js';

/**
 * InfoboxExtractor Subsystem:
 * Parses Wikipedia .infobox side tables into structured key-value pairs while preserving raw HTML.
 */
export class InfoboxExtractor {
  /**
   * Extracts infobox side table metadata from Cheerio document.
   *
   * @param $ Cheerio document instance
   * @returns WikiInfobox object or undefined if not found
   */
  public extractInfobox($: cheerio.CheerioAPI): WikiInfobox | undefined {
    const infoboxTable = $('table.infobox').first();
    if (infoboxTable.length === 0) return undefined;

    const rawHtml = $.html(infoboxTable);
    const title =
      infoboxTable.find('caption, th.infobox-title, th.caption').first().text().trim() || undefined;

    const data: Record<string, string> = {};

    infoboxTable.find('tr').each((_, el) => {
      const row = $(el);
      const th = row.find('th').first();
      const td = row.find('td').first();

      if (th.length > 0 && td.length > 0) {
        const key = th.text().trim().replace(/\s+/g, ' ');
        const value = td.text().trim().replace(/\s+/g, ' ');
        if (key && value) {
          data[key] = value;
        }
      }
    });

    return {
      title,
      data,
      html: rawHtml,
    };
  }
}
