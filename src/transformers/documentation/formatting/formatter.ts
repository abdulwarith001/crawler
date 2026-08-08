import { SectionFilter } from '../filter/sectionFilter.js';

/**
 * Formatter Subsystem:
 * Formats documentation headers, API signatures, code examples, callouts, and notes
 * matching the LLM training document specification layout with single-line Key: Value metadata headers.
 */
export class Formatter {
  private readonly sectionFilter = new SectionFilter();

  /**
   * Formats documentation page header using single-line Key: Value pairs.
   */
  public formatHeader(source: string, title: string, url?: string): string {
    const parts: string[] = [];

    parts.push(`Source: ${source}`);
    parts.push(`Title: ${title}`);

    if (url && url.trim()) {
      parts.push(`URL: ${url.trim()}`);
    }

    return parts.join('\n');
  }

  /**
   * Formats section block based on section type (heading, paragraph, example, warning, api-reference).
   */
  public formatSection(section: any): string {
    if (!section) return '';

    const type = (section.type || '').toLowerCase();
    let text = (section.text || '').trim();
    const code = (section.code || section.snippet || '').trim();

    // Clean residual CSS declarations and UI noise
    text = this.sectionFilter.cleanSectionText(text);

    if (!text && type !== 'example' && type !== 'tutorial') return '';

    if (type === 'heading') {
      const level = section.level || 2;
      const prefix = '#'.repeat(Math.min(Math.max(level, 1), 6));
      return `${prefix} ${text}`;
    }

    if (type === 'example' || type === 'tutorial') {
      const lang = section.language || 'js';
      const snippet = code || text;
      return `Example:\n\`\`\`${lang}\n${snippet}\n\`\`\``;
    }

    if (type === 'api-reference') {
      return `API Reference:\n${text}`;
    }

    if (type === 'warning' || type === 'tip' || type === 'callout') {
      const titleTag = type.toUpperCase();
      return `[${titleTag}]\n${text}`;
    }

    return text;
  }
}
