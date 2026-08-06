import * as cheerio from 'cheerio';
import { WikiTable } from '../types/index.js';

/**
 * TableExtractor Subsystem:
 * Extracts standard Wikipedia content data tables (excluding .infobox) into 2D matrices.
 */
export class TableExtractor {
  /**
   * Extracts standard data tables from Cheerio document (excluding .infobox).
   *
   * @param $ Cheerio document instance
   * @returns Array of WikiTable objects
   */
  public extractTables($: cheerio.CheerioAPI): WikiTable[] {
    const tables: WikiTable[] = [];

    $('table.wikitable, table.grid, table:not(.infobox):not(.navbox)').each((_, el) => {
      const tableEl = $(el);
      const rawHtml = $.html(tableEl);

      const headers: string[] = [];
      tableEl.find('tr').first().find('th, td').each((_, cell) => {
        headers.push($(cell).text().trim().replace(/\s+/g, ' '));
      });

      const rows: string[][] = [];
      tableEl.find('tr').slice(1).each((_, rowEl) => {
        const rowCells: string[] = [];
        $(rowEl).find('td, th').each((_, cell) => {
          rowCells.push($(cell).text().trim().replace(/\s+/g, ' '));
        });
        if (rowCells.length > 0) {
          rows.push(rowCells);
        }
      });

      if (headers.length > 0 || rows.length > 0) {
        tables.push({
          headers,
          rows,
          html: rawHtml,
        });
      }
    });

    return tables;
  }
}
