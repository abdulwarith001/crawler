/**
 * Cleans Reddit Markdown formatting, stripping bot boilerplate, HTML entities, and tracker links.
 */
export class RedditMarkdownCleaner {
  public static clean(text: string): string {
    if (!text) return '';

    let cleaned = text;

    // 1. Normalize zero-width spaces and HTML entities
    cleaned = cleaned
      .replace(/&amp;#x200B;/gi, '')
      .replace(/&#x200B;/gi, '')
      .replace(/&amp;nbsp;/gi, ' ')
      .replace(/&nbsp;/gi, ' ')
      .replace(/&gt;/g, '>')
      .replace(/&lt;/g, '<')
      .replace(/&amp;/g, '&');

    // 2. Strip standard Reddit bot disclaimers
    cleaned = cleaned
      .replace(/\*I am a bot, and this action was performed automatically[\s\S]*?\*/gi, '')
      .replace(/Please \[contact the moderators of this subreddit\][\s\S]*?\./gi, '');

    // 3. Normalize user tags and subreddit links
    cleaned = cleaned
      .replace(/\/u\/[A-Za-z0-9_-]+/g, '')
      .replace(/u\/[A-Za-z0-9_-]+/g, '');

    // 4. Strip markdown table alignment rows (e.g. |---|---|)
    cleaned = cleaned.replace(/^\|?(\s*:?-+:?\s*\|)+\s*$/gm, '');

    // 5. Trim redundant empty lines (max 2 consecutive newlines)
    cleaned = cleaned.replace(/\n{3,}/g, '\n\n').trim();

    return cleaned;
  }

  public static isAutoModerator(author?: string, body?: string): boolean {
    if (!author && !body) return false;
    const authorLower = (author || '').toLowerCase();
    const bodyLower = (body || '').toLowerCase();

    if (authorLower === 'automoderator' || authorLower === 'bot') return true;
    if (bodyLower.includes('i am a bot, and this action was performed automatically')) return true;
    if (bodyLower.includes('this post was removed') || bodyLower.includes('[removed]') || bodyLower.includes('[deleted]')) return true;

    return false;
  }
}
