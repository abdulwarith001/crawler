import { SectionFilter } from '../filter/sectionFilter.js';
import { Formatter } from './formatter.js';
import { TransformedDocDoc } from '../types/index.js';

/**
 * DocumentBuilder Subsystem:
 * Assembles extracted documentation datasets, filters sections using SectionFilter,
 * invokes Formatter for styling layout, and computes token and line metrics.
 */
export class DocumentBuilder {
  private readonly sectionFilter: SectionFilter;
  private readonly formatter: Formatter;

  constructor(customFilter?: SectionFilter, customFormatter?: Formatter) {
    this.sectionFilter = customFilter || new SectionFilter();
    this.formatter = customFormatter || new Formatter();
  }

  /**
   * Assembles an extracted documentation dataset into a TransformedDocDoc LLM training payload.
   *
   * @param rawExtracted Extracted documentation JSON object
   * @returns TransformedDocDoc object
   */
  public buildDocument(rawExtracted: any): TransformedDocDoc {
    const pageObj = rawExtracted.page || {};
    const rawTitle = pageObj.title || rawExtracted.title || rawExtracted.heading || rawExtracted.pageTitle || 'Documentation';
    const title = rawTitle.split('–')[0].trim();

    const url = pageObj.url || rawExtracted.url || rawExtracted.link || '';
    const source = rawExtracted.source || rawExtracted.site || 'Documentation';

    const parts: string[] = [];

    // 1. Page Header
    parts.push(this.formatter.formatHeader(source, title, url));

    // 2. Process Sections
    const rawSections: any[] = Array.isArray(rawExtracted.sections) ? rawExtracted.sections : [];
    const includedSections: any[] = [];

    for (const section of rawSections) {
      if (this.sectionFilter.shouldIncludeSection(section)) {
        includedSections.push(section);
        const formatted = this.formatter.formatSection(section);
        if (formatted) {
          parts.push(formatted);
        }
      }
    }

    const fullText = parts.join('\n\n');
    const totalLines = fullText.split('\n').length;
    const estimatedTokens = Math.ceil(fullText.length / 4);

    const safeSlug = title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 64);
    const id = `doc-${safeSlug || 'page'}`;

    return {
      id,
      source: 'documentation',
      title,
      url,
      text: fullText,
      metadata: {
        transformedAt: new Date().toISOString(),
        totalSectionsIncluded: includedSections.length,
        totalLines,
        estimatedTokens,
      },
    };
  }
}
