/**
 * Formatter Subsystem for Wikipedia Transformer:
 * Formats Wikipedia Article Title, Summary, Section headings, Content data tables, and Lists
 * matching the unified LLM training document specification layout with single-line Key: Value metadata pairs.
 */
export class Formatter {
  /**
   * Formats Article Title & Header with single-line Key: Value pairs.
   */
  public formatHeader(title: string, category?: string, url?: string): string {
    const parts: string[] = [];

    parts.push(`Title: ${title}`);

    if (category && category.trim()) {
      parts.push(`Category: ${category.trim()}`);
    }

    parts.push(`Source: Wikipedia`);

    if (url && url.trim()) {
      parts.push(`URL: ${url.trim()}`);
    }

    return parts.join('\n');
  }

  /**
   * Formats Title header.
   */
  public formatTitle(title: string): string {
    return this.formatHeader(title);
  }

  /**
   * Formats Summary / Lead paragraph block.
   */
  public formatSummary(summaryText: string): string {
    if (!summaryText || !summaryText.trim()) return '';
    return `Summary:\n${summaryText.trim()}`;
  }

  /**
   * Formats a Section heading and paragraphs.
   */
  public formatSection(heading: string, text?: string): string {
    if (!heading && !text) return '';

    const parts: string[] = [];
    if (heading && heading.trim()) {
      parts.push(`## ${heading.trim()}`);
    }

    if (text && text.trim()) {
      parts.push(text.trim());
    }

    return parts.join('\n\n');
  }

  /**
   * Formats a 2D table matrix into clean Markdown table string.
   */
  public formatTable(headers?: string[], rows?: string[][], title?: string): string {
    if (!rows || rows.length === 0) return '';

    const lines: string[] = [];
    if (title) {
      lines.push(`Table: ${title}`);
    }

    if (headers && headers.length > 0) {
      lines.push(`| ${headers.join(' | ')} |`);
      lines.push(`| ${headers.map(() => '---').join(' | ')} |`);
    }

    for (const row of rows) {
      lines.push(`| ${row.join(' | ')} |`);
    }

    return lines.join('\n');
  }
}
