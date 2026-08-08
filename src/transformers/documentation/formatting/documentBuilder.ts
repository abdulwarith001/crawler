import { createHash } from 'node:crypto';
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
   * Computes a normalized MD5 hash for a code block to prevent duplicate snippets.
   */
  private getCodeHash(code: string): string {
    const normalized = code.replace(/\s+/g, ' ').trim();
    return createHash('md5').update(normalized).digest('hex');
  }

  /**
   * Assembles an extracted documentation dataset into a TransformedDocDoc LLM training payload.
   *
   * @param rawExtracted Extracted documentation JSON object
   * @returns TransformedDocDoc object
   */
  public buildDocument(rawExtracted: any): TransformedDocDoc {
    const pageObj = rawExtracted.page || {};
    const title = (pageObj.title || rawExtracted.title || rawExtracted.heading || rawExtracted.pageTitle || 'Documentation').trim();
    const url = pageObj.url || rawExtracted.url || rawExtracted.link || '';

    const parts: string[] = [];
    const seenCodeHashes = new Set<string>();

    // 1. Process Sections (Preserves markdown # Headings, ```code blocks```, and prose)
    const rawSections: any[] = Array.isArray(rawExtracted.sections) ? rawExtracted.sections : [];
    const includedSections: any[] = [];
    let hasCodeInSections = false;

    for (const section of rawSections) {
      if (this.sectionFilter.shouldIncludeSection(section)) {
        includedSections.push(section);

        const codeSnippet = (section.code || section.snippet || '').trim();
        if (codeSnippet) {
          const hash = this.getCodeHash(codeSnippet);
          if (seenCodeHashes.has(hash)) {
            continue; // Skip duplicate code block section
          }
          seenCodeHashes.add(hash);
        }

        const formatted = this.formatter.formatSection(section);
        if (formatted) {
          parts.push(formatted);
          if (section.type === 'example' || section.type === 'tutorial' || formatted.includes('```')) {
            hasCodeInSections = true;
          }
        }
      }
    }

    // 2. Process Standalone Code Blocks (deduplicated against sections)
    if (!hasCodeInSections && Array.isArray(rawExtracted.codeBlocks)) {
      for (const block of rawExtracted.codeBlocks) {
        const code = (block.code || block.snippet || '').trim();
        if (code) {
          const hash = this.getCodeHash(code);
          if (!seenCodeHashes.has(hash)) {
            seenCodeHashes.add(hash);
            const lang = block.language || 'js';
            parts.push(`Example:\n\`\`\`${lang}\n${code}\n\`\`\``);
          }
        }
      }
    }

    // 3. Fallback for content/body text if no sections/codeBlocks were found
    if (parts.length === 0 && (rawExtracted.body || rawExtracted.content || rawExtracted.text)) {
      const fallbackText = this.sectionFilter.cleanSectionText(
        rawExtracted.body || rawExtracted.content || rawExtracted.text || ''
      );
      if (fallbackText) {
        parts.push(fallbackText);
      }
    }

    // 4. Delimiter
    parts.push('<|endofdoc|>');

    const documentText = parts.join('\n\n');
    const lineCount = documentText.split('\n').length;
    const tokenCount = Math.ceil(documentText.length / 4);

    const urlHash = createHash('sha256').update(url || title).digest('hex').slice(0, 8);
    const safeSlug = title.toLowerCase().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 48);
    const docId = `doc-${safeSlug || 'page'}-${urlHash}`;

    return {
      id: docId,
      source: 'documentation',
      title,
      url,
      text: documentText,
      metadata: {
        totalSectionsIncluded: includedSections.length,
        totalCodeBlocksIncluded: Math.floor((documentText.match(/```/g) || []).length / 2),
        totalLines: lineCount,
        estimatedTokens: tokenCount,
        transformedAt: new Date().toISOString(),
      },
    };
  }
}
