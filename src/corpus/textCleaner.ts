/**
 * TextCleaner responsibility:
 * Cleans and normalizes raw text for language model pre-training.
 * Strips HTML entities, web boilerplate footers, duplicate whitespace, and normalizes Unicode.
 */
export class TextCleaner {
  private static readonly BOILERPLATE_PATTERNS = [
    /Browser compatibility[\s\S]*$/i,
    /See also[\s\S]*$/i,
    /Last modified[\s\S]*$/i,
    /Specifications[\s\S]*$/i,
    /Full compatibility[\s\S]*$/i,
    /Baseline Widely available[\s\S]*?Learn more/gi,
  ];

  private static readonly HTML_ENTITIES: Array<[RegExp, string]> = [
    [/&amp;/g, '&'],
    [/&lt;/g, '<'],
    [/&gt;/g, '>'],
    [/&quot;/g, '"'],
    [/&#39;/g, "'"],
    [/&nbsp;/g, ' '],
    [/&mdash;/g, '—'],
    [/&ndash;/g, '–'],
  ];

  clean(text: string): string {
    if (!text || text.trim().length === 0) {
      return '';
    }

    let cleaned = text;

    // 1. Decode HTML Entities
    for (const [entityRegex, replacement] of TextCleaner.HTML_ENTITIES) {
      cleaned = cleaned.replace(entityRegex, replacement);
    }

    // 2. Remove Common Web Boilerplate Footers & Sections
    for (const pattern of TextCleaner.BOILERPLATE_PATTERNS) {
      cleaned = cleaned.replace(pattern, '');
    }

    // 3. Remove Control Characters (except newlines \n and tabs \t)
    cleaned = cleaned.replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '');

    // 4. Normalize Excessive Spaces (keep newlines intact)
    cleaned = cleaned
      .split('\n')
      .map((line) => line.replace(/[ \t]+/g, ' ').trim())
      .join('\n');

    // 5. Collapse 3+ consecutive newlines into 2 (preserve paragraph separation)
    cleaned = cleaned.replace(/\n{3,}/g, '\n\n');

    return cleaned.trim();
  }
}
