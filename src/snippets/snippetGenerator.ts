export interface SnippetGeneratorConfig {
  maxLength?: number; // Default max character length (default: 200)
}

/**
 * SnippetGenerator responsibility:
 * Extracts concise, query-relevant text snippets centered around query keywords, trimming long chunks cleanly at word boundaries.
 */
export class SnippetGenerator {
  private maxLength: number;

  constructor(config: SnippetGeneratorConfig = {}) {
    this.maxLength = config.maxLength ?? 200;
  }

  generate(text: string, queryText?: string, customMaxLength?: number): string {
    if (!text || text.trim().length === 0) {
      return '';
    }

    const limit = customMaxLength ?? this.maxLength;
    const cleanText = text.replace(/\s+/g, ' ').trim();

    if (cleanText.length <= limit) {
      return cleanText;
    }

    // 1. Locate position of first query token in text
    let targetIndex = 0;
    if (queryText && queryText.trim().length > 0) {
      const tokens = queryText
        .toLowerCase()
        .split(/\s+/)
        .filter((t) => t.length > 2);

      const lowerText = cleanText.toLowerCase();

      for (const token of tokens) {
        const found = lowerText.indexOf(token);
        if (found !== -1) {
          targetIndex = found;
          break;
        }
      }
    }

    // 2. Center window of `limit` characters around targetIndex
    let start = Math.max(0, targetIndex - Math.floor(limit / 4));
    let end = start + limit;

    if (end > cleanText.length) {
      end = cleanText.length;
      start = Math.max(0, end - limit);
    }

    // 3. Trim to complete word boundaries
    if (start > 0) {
      const spaceAfter = cleanText.indexOf(' ', start);
      if (spaceAfter !== -1 && spaceAfter < start + 20) {
        start = spaceAfter + 1;
      }
    }

    if (end < cleanText.length) {
      const spaceBefore = cleanText.lastIndexOf(' ', end);
      if (spaceBefore !== -1 && spaceBefore > end - 20) {
        end = spaceBefore;
      }
    }

    let snippet = cleanText.slice(start, end).trim();

    if (start > 0) snippet = `... ${snippet}`;
    if (end < cleanText.length) snippet = `${snippet} ...`;

    return snippet;
  }
}
