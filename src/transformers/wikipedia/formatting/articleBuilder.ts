import { WikiFilter } from '../filter/wikiFilter.js';
import { Formatter } from './formatter.js';
import { TransformedWikiDoc } from '../types/index.js';

/**
 * ArticleBuilder Subsystem:
 * Assembles extracted Wikipedia article datasets, sanitizes text using WikiFilter,
 * invokes Formatter for factual article layout styling, and computes token and line metrics.
 */
export class ArticleBuilder {
  private readonly wikiFilter: WikiFilter;
  private readonly formatter: Formatter;

  constructor(customFilter?: WikiFilter, customFormatter?: Formatter) {
    this.wikiFilter = customFilter || new WikiFilter();
    this.formatter = customFormatter || new Formatter();
  }

  /**
   * Assembles an extracted Wikipedia article dataset into a TransformedWikiDoc LLM training payload.
   *
   * @param rawExtracted Extracted Wikipedia JSON object
   * @returns TransformedWikiDoc object
   */
  public buildDocument(rawExtracted: any): TransformedWikiDoc {
    const articleObj = rawExtracted.article || {};
    const rawTitle = articleObj.title || rawExtracted.title || rawExtracted.heading || 'Wikipedia Article';
    const url = articleObj.url || rawExtracted.url || rawExtracted.link || '';
    
    const summaryObj = rawExtracted.summary;
    const rawSummary = typeof summaryObj === 'object' ? summaryObj?.text || '' : summaryObj || rawExtracted.lead || '';

    const title = this.wikiFilter.sanitizeText(rawTitle);
    const summary = this.wikiFilter.sanitizeText(rawSummary);

    const parts: string[] = [];

    // 1. Title
    parts.push(this.formatter.formatTitle(title));

    // 2. Summary
    if (summary) {
      parts.push(this.formatter.formatSummary(summary));
    }

    // 3. Process Sections
    const rawSections: any[] = Array.isArray(rawExtracted.sections) ? rawExtracted.sections : [];
    let totalSectionsIncluded = 0;

    for (const sec of rawSections) {
      const heading = sec.title || sec.heading || '';
      if (!this.wikiFilter.shouldIncludeSection(heading)) {
        continue;
      }

      const text = this.wikiFilter.sanitizeText(sec.content || sec.text || sec.body || '');
      const formatted = this.formatter.formatSection(heading, text);
      if (formatted) {
        parts.push(formatted);
        totalSectionsIncluded++;
      }
    }

    // 4. Process Tables
    const rawTables: any[] = Array.isArray(rawExtracted.tables) ? rawExtracted.tables : [];
    let totalTablesIncluded = 0;

    for (const tbl of rawTables) {
      const headers: string[] = Array.isArray(tbl.headers) ? tbl.headers : [];
      const rows: string[][] = Array.isArray(tbl.rows) ? tbl.rows : [];
      const tblTitle = tbl.caption || tbl.title || '';

      const formattedTbl = this.formatter.formatTable(headers, rows, tblTitle);
      if (formattedTbl) {
        parts.push(formattedTbl);
        totalTablesIncluded++;
      }
    }

    const fullText = parts.join('\n\n');
    const totalLines = fullText.split('\n').length;
    const estimatedTokens = Math.ceil(fullText.length / 4);

    const safeSlug = title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
    const id = `wiki-${safeSlug || 'article'}`;

    return {
      id,
      source: 'wikipedia',
      title,
      url,
      text: fullText,
      metadata: {
        transformedAt: new Date().toISOString(),
        totalSectionsIncluded,
        totalTablesIncluded,
        totalLines,
        estimatedTokens,
      },
    };
  }
}
