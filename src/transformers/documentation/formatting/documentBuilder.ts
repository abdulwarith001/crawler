import { createHash } from 'node:crypto';
import { SectionFilter } from '../filter/sectionFilter.js';
import { Formatter } from './formatter.js';
import { TransformedDocDoc } from '../types/index.js';
import { isMeaningfulCodeBlock } from '../quality/codeBlockVerifier.js';

function cleanTitleString(raw: string): string {
  if (!raw) return 'Documentation';
  return raw
    .replace(/(MDN)+/gi, 'MDN')
    .replace(/MDNMDN[A-Za-z]*/gi, 'MDN')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * DocumentBuilder Subsystem:
 * Assembles extracted documentation datasets, filters sections using SectionFilter,
 * invokes Formatter for styling layout, and computes token and line metrics.
 *
 * Returns null if the document contains zero accepted sections and zero valid code blocks.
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
   * @returns TransformedDocDoc object or null if rejected due to zero content
   */
  public buildDocument(rawExtracted: any): TransformedDocDoc | null {
    if (!rawExtracted) return null;

    const pageObj = rawExtracted.page || {};
    const rawTitleStr = (pageObj.title || rawExtracted.title || rawExtracted.heading || rawExtracted.pageTitle || 'Documentation').trim();
    const title = cleanTitleString(rawTitleStr);
    const url = pageObj.url || rawExtracted.url || rawExtracted.link || '';

    const parts: string[] = [];
    const seenCodeHashes = new Set<string>();

    const rawSections: any[] = Array.isArray(rawExtracted.sections) ? rawExtracted.sections : [];
    const includedSections: any[] = [];
    let validCodeBlocksEmitted = 0;

    // 1. Process Sections
    for (const section of rawSections) {
      if (this.sectionFilter.shouldIncludeSection(section)) {
        includedSections.push(section);

        const codeSnippet = (section.code || section.snippet || '').trim();
        if (codeSnippet && isMeaningfulCodeBlock(codeSnippet)) {
          const hash = this.getCodeHash(codeSnippet);
          if (!seenCodeHashes.has(hash)) {
            seenCodeHashes.add(hash);
            validCodeBlocksEmitted++;
          }
        }

        const formatted = this.formatter.formatSection(section);
        if (formatted) {
          parts.push(formatted);
        }
      }
    }

    // 2. Process Standalone Code Blocks (deduplicated against sections)
    if (Array.isArray(rawExtracted.codeBlocks)) {
      for (const block of rawExtracted.codeBlocks) {
        const code = (block.code || block.snippet || '').trim();
        if (code && isMeaningfulCodeBlock(code)) {
          const hash = this.getCodeHash(code);
          if (!seenCodeHashes.has(hash)) {
            seenCodeHashes.add(hash);
            validCodeBlocksEmitted++;
            const lang = block.language || 'js';
            parts.push(`Example:\n\`\`\`${lang}\n${code}\n\`\`\``);
          }
        }
      }
    }

    // MANDATORY HARDENING: Reject document if 0 accepted sections AND 0 valid code blocks
    if (includedSections.length === 0 && validCodeBlocksEmitted === 0) {
      return null;
    }

    // Delimiter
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
        totalCodeBlocksIncluded: validCodeBlocksEmitted,
        totalLines: lineCount,
        estimatedTokens: tokenCount,
        transformedAt: new Date().toISOString(),
      },
    };
  }
}
