/**
 * StackFilter Subsystem:
 * Strips platform metadata noise (vote scores, user reputation, timestamps, ads, related links),
 * converts raw HTML markup into clean Markdown, and picks accepted/top answers and high-value comments.
 */
export class StackFilter {
  private readonly noisePatterns = [
    /asked \d+ (years?|months?|days?|hours?|mins?) ago/gi,
    /modified \d+ (years?|months?|days?|hours?|mins?) ago/gi,
    /viewed \d+[kM]? times/gi,
    /improve this (question|answer)/gi,
    /\b(share|follow)\b/gi,
    /edited \w+ \d+ at \d+:\d+/gi,
    /copyright \d{4}/gi,
    // Conversational forum boilerplate & signatures
    /\b(hope this helps|hope it helps)[.!]/gi,
    /\blet me know if (you have|there are) any questions[.!]/gi,
    /\bthanks in advance[.!]/gi,
    /\bany help (is|would be) (greatly )?appreciated[.!]/gi,
    /\bcheers,?\s*$/gim,
    /\bregards,?\s*$/gim,
    /^\s*edit:\s*/gim,
    /^\s*update:\s*/gim,
  ];

  /**
   * Converts raw HTML markup into clean Markdown text.
   *
   * @param html Raw HTML input string
   * @returns Clean Markdown string
   */
  public convertHtmlToMarkdown(html: string): string {
    if (!html || typeof html !== 'string') return '';

    let text = html;

    // Decode HTML entities
    text = text
      .replace(/&lt;/gi, '<')
      .replace(/&gt;/gi, '>')
      .replace(/&amp;/gi, '&')
      .replace(/&quot;/gi, '"')
      .replace(/&#39;/gi, "'")
      .replace(/&nbsp;/gi, ' ');

    // Pre/Code blocks: <pre><code>...</code></pre> -> ```\n...\n```
    text = text.replace(/<pre[^>]*><code[^>]*>([\s\S]*?)<\/code><\/pre>/gi, (_, code) => {
      const cleanCode = code.trim();
      return `\n\n\`\`\`\n${cleanCode}\n\`\`\`\n\n`;
    });

    // Inline code: <code>...</code> -> `...`
    text = text.replace(/<code[^>]*>([\s\S]*?)<\/code>/gi, (_, code) => {
      return `\`${code.trim()}\``;
    });

    // Paragraphs & Block elements
    text = text.replace(/<\/p>/gi, '\n\n');
    text = text.replace(/<h[1-6][^>]*>(.*?)<\/h[1-6]>/gi, (_, title) => `\n\n### ${title.trim()}\n\n`);

    // Line breaks
    text = text.replace(/<br\s*\/?>/gi, '\n');

    // List items
    text = text.replace(/<li[^>]*>(.*?)<\/li>/gi, (_, item) => `\n- ${item.trim()}`);

    // Formatting
    text = text.replace(/<(strong|b)[^>]*>(.*?)<\/(strong|b)>/gi, (_, __, content) => `**${content.trim()}**`);
    text = text.replace(/<(em|i)[^>]*>(.*?)<\/(em|i)>/gi, (_, __, content) => `*${content.trim()}*`);

    // Links: <a href="url">label</a> -> label
    text = text.replace(/<a[^>]*href="([^"]*)"[^>]*>(.*?)<\/a>/gi, (_, url, label) => {
      const cleanLabel = label.replace(/<[^>]+>/g, '').trim();
      return cleanLabel || url;
    });

    // Strip remaining HTML tags
    text = text.replace(/<[^>]+>/g, '');

    return text;
  }

  /**
   * Cleans text by stripping metadata noise and converting HTML markup to Markdown.
   *
   * @param rawText Input raw HTML/Markdown text string
   * @returns Sanitized text string
   */
  public sanitizeText(rawText?: string): string {
    if (!rawText || typeof rawText !== 'string') return '';

    let cleaned = this.convertHtmlToMarkdown(rawText);

    for (const pattern of this.noisePatterns) {
      cleaned = cleaned.replace(pattern, '');
    }

    return cleaned.replace(/[ \t]{2,}/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
  }

  /**
   * Selects the best answer from array (accepted answer preferred, or top community answer).
   *
   * @param answers Array of StackAnswer objects
   * @returns Best StackAnswer or null
   */
  public selectBestAnswer(answers?: any[]): any | null {
    if (!answers || !Array.isArray(answers) || answers.length === 0) return null;

    const accepted = answers.find((a) => a.is_accepted === true);
    if (accepted) return accepted;

    // Fall back to top voted answer
    const sorted = [...answers].sort((a, b) => (b.score || 0) - (a.score || 0));
    return sorted[0] || null;
  }

  /**
   * Filters high-value comments, removing user profile noise.
   *
   * @param comments Array of StackComment objects
   * @returns Filtered array of comment strings
   */
  public filterComments(comments?: any[]): string[] {
    if (!comments || !Array.isArray(comments)) return [];

    const result: string[] = [];
    for (const c of comments) {
      const text = this.sanitizeText(c.body || c.text || c.content);
      if (text && text.length > 10) {
        result.push(text);
      }
    }
    return result;
  }
}
