import * as cheerio from 'cheerio';
import { WikiReference } from '../types/index.js';

/**
 * ReferenceExtractor Subsystem:
 * Extracts footnote references and citations (.reflist, ol.references) from Cheerio document.
 */
export class ReferenceExtractor {
  /**
   * Extracts footnote references/citations from Cheerio document.
   *
   * @param $ Cheerio document instance
   * @returns Array of WikiReference objects
   */
  public extractReferences($: cheerio.CheerioAPI): WikiReference[] {
    const references: WikiReference[] = [];

    // Scan ol.references li or .reflist li
    $('.reflist ol li, ol.references li').each((index, el) => {
      const li = $(el);
      const id = li.attr('id') || `cite_note-${index + 1}`;
      const text = li.text().trim();
      const link = li.find('a.external, a[href^="http"]').first();
      const url = link.attr('href');

      references.push({
        id,
        num: index + 1,
        text,
        url: url || undefined,
      });
    });

    return references;
  }
}
