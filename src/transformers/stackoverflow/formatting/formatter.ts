/**
 * Formatter Subsystem for StackOverflow Transformer:
 * Formats Stack Overflow Questions, Answers, Code blocks, and Comments with single-line Key: Value headers
 * matching the unified LLM training document specification layout.
 */
export class Formatter {
  /**
   * Formats Question header block with single-line Key: Value pairs.
   */
  public formatHeader(title: string, tags?: string[], url?: string): string {
    const parts: string[] = [];

    parts.push(`Title: ${title}`);

    if (tags && Array.isArray(tags) && tags.length > 0) {
      parts.push(`Tags: ${tags.join(', ')}`);
    }

    parts.push(`Source: Stack Overflow`);

    if (url && url.trim()) {
      parts.push(`URL: ${url.trim()}`);
    }

    return parts.join('\n');
  }

  /**
   * Formats Question header and body.
   */
  public formatQuestion(title: string, body?: string, tags?: string[], url?: string): string {
    const header = this.formatHeader(title, tags, url);
    if (!body || !body.trim()) {
      return header;
    }
    return `${header}\n\nQuestion:\n${body.trim()}`;
  }

  /**
   * Formats Answer section (Accepted or Community Answer).
   */
  public formatAnswer(answerText: string, isAccepted = false): string {
    if (!answerText || !answerText.trim()) return '';

    const label = isAccepted ? 'Accepted Answer' : 'Top Answer';
    return `${label}:\n${answerText.trim()}`;
  }

  /**
   * Formats Code blocks with language tags.
   */
  public formatCodeBlocks(codeBlocks?: any[]): string {
    if (!codeBlocks || !Array.isArray(codeBlocks) || codeBlocks.length === 0) return '';

    const blocks: string[] = [];
    for (const cb of codeBlocks) {
      const code = (cb.code || cb.snippet || '').trim();
      if (!code) continue;

      const lang = cb.language || cb.detectedLanguage || 'js';
      blocks.push(`\`\`\`${lang}\n${code}\n\`\`\``);
    }

    if (blocks.length === 0) return '';
    return `Code:\n${blocks.join('\n\n')}`;
  }

  /**
   * Formats high-value comments section.
   */
  public formatComments(comments?: string[]): string {
    if (!comments || !Array.isArray(comments) || comments.length === 0) return '';

    const filtered = comments.filter((c) => c && c.trim());
    if (filtered.length === 0) return '';

    return `Comments:\n${filtered.map((c) => `- ${c.trim()}`).join('\n')}`;
  }
}
