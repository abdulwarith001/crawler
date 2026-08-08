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
    const headerSource = rawExtracted.source || rawExtracted.site || 'Documentation';

    const parts: string[] = [];

    // 1. Page Header
    parts.push(this.formatter.formatHeader(headerSource, title, url));

    // 2. Process Sections
    const rawSections: any[] = Array.isArray(rawExtracted.sections) ? rawExtracted.sections : [];
    const includedSections: any[] = [];
    let hasCodeInSections = false;

    for (const section of rawSections) {
      if (this.sectionFilter.shouldIncludeSection(section)) {
        includedSections.push(section);
        const formatted = this.formatter.formatSection(section);
        if (formatted) {
          parts.push(formatted);
          if (section.type === 'example' || section.type === 'tutorial' || formatted.includes('```')) {
            hasCodeInSections = true;
          }
        }
      }
    }

    // 3. Process Code Blocks (if not already embedded in sections)
    if (!hasCodeInSections && Array.isArray(rawExtracted.codeBlocks)) {
      for (const block of rawExtracted.codeBlocks) {
        const code = (block.code || block.snippet || '').trim();
        if (code) {
          const lang = block.language || 'text';
          parts.push(`\`\`\`${lang}\n${code}\n\`\`\``);
        }
      }
    }

    // 4. Fallback for raw body/text/content
    if (parts.length === 1 && (rawExtracted.body || rawExtracted.content || rawExtracted.text)) {
      const fallbackText = (rawExtracted.body || rawExtracted.content || rawExtracted.text || '').trim();
      if (fallbackText) {
        parts.push(fallbackText);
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
        totalSectionsIncluded: includedSections.length,
        totalLines,
        estimatedTokens,
        transformedAt: new Date().toISOString(),
      },
    };
  }
}
