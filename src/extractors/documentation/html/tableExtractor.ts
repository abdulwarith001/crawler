import * as cheerio from 'cheerio';
import { DocTable } from '../types/index.js';

/**
 * TableExtractor Subsystem:
 * Parses <table> HTML elements, extracting header arrays and row cell matrices
 * while preserving full raw HTML markup.
 */
export class TableExtractor {
  /**
   * Extracts data tables from Cheerio DOM instance.
   *
   * @param $ CheerioAPI instance
   * @returns Array of DocTable objects
   */
  public extractTables($: cheerio.CheerioAPI): DocTable[] {
    const tables: DocTable[] = [];

    $('table').each((_, el) => {
      const tableEl = $(el);
      const headers: string[] = [];
      const rows: string[][] = [];

      // Extract headers from <thead> or <th> tags
      tableEl.find('th').each((_, th) => {
        headers.push($(th).text().trim());
      });

      // Extract rows from <tbody> or <tr> with <td>
      tableEl.find('tr').each((_, tr) => {
        const rowCells: string[] = [];
        const tds = $(tr).find('td');

        if (tds.length > 0) {
          tds.each((_, td) => {
            rowCells.push($(td).text().trim());
          });
          rows.push(rowCells);
        }
      });

      tables.push({
        headers,
        rows,
        html: $.html(tableEl),
      });
    });

    return tables;
  }
}
