export class WikitextCleaner {
  /**
   * Extracts category strings from raw wikitext.
   */
  public extractCategories(wikitext: string): string[] {
    const categories: string[] = [];
    const categoryRegex = /\[\[Category:\s*([^\]|]+)(?:\|[^\]]*)?\]\]/gi;
    let match;
    while ((match = categoryRegex.exec(wikitext)) !== null) {
      if (match[1]) {
        categories.push(match[1].trim());
      }
    }
    return categories;
  }

  /**
   * Checks if an article is a disambiguation page or list.
   */
  public isDisambiguationOrList(title: string, wikitext: string): boolean {
    const lowerTitle = title.toLowerCase();
    if (
      lowerTitle.startsWith('list of ') ||
      lowerTitle.startsWith('index of ') ||
      lowerTitle.startsWith('glossary of ') ||
      lowerTitle.endsWith('(disambiguation)')
    ) {
      return true;
    }

    const lowerWikitext = wikitext.toLowerCase();
    if (
      lowerWikitext.includes('{{disambiguation') ||
      lowerWikitext.includes('{{disambig') ||
      lowerWikitext.includes('{{hndis') ||
      lowerWikitext.includes('{{disambig-cleanup')
    ) {
      return true;
    }

    return false;
  }

  /**
   * Cleans raw Wikitext into high-quality training Markdown.
   */
  public cleanWikitext(title: string, wikitext: string): string {
    if (!wikitext) return '';

    let text = wikitext;

    // 1. Remove XML/HTML comments
    text = text.replace(/<!--[\s\S]*?-->/g, '');

    // 2. Remove references <ref>...</ref> and self-closing <ref ... />
    text = text.replace(/<ref\b[^>]*>[\s\S]*?<\/ref>/gi, '');
    text = text.replace(/<ref\b[^>]*\/>/gi, '');

    // 3. Remove citations tags like [1], [citation needed]
    text = text.replace(/\[\d+\]/g, '');

    // 4. Remove common noise tags
    text = text.replace(/<(?:math|chem)\b[^>]*>([\s\S]*?)<\/(?:math|chem)>/gi, '$1');
    text = text.replace(/<\/?(?:div|span|small|big|sub|sup|b|i|u|tt|code|pre|blockquote|center|gallery|table|tr|th|td)\b[^>]*>/gi, '');

    // 5. Remove media links [[File:...]] and [[Image:...]] with potential nested brackets
    text = text.replace(/\[\[(?:File|Image):[^\]]*\]\]/gi, '');

    // 6. Remove category links [[Category:...]]
    text = text.replace(/\[\[Category:[^\]]*\]\]/gi, '');

    // 7. Strip curly-brace templates {{...}}
    // Run up to 4 passes to handle nested templates like {{cite {{...}}}}
    for (let i = 0; i < 4; i++) {
      text = text.replace(/\{\{[^{}]*\}\}/g, '');
    }

    // 8. Convert Wikilinks [[Target|Anchor]] -> Anchor, and [[Target]] -> Target
    text = text.replace(/\[\[(?:[^|\]]*\|)?([^\]]+)\]\]/g, '$1');

    // 9. Convert external links [http://example.com Link Text] -> Link Text
    text = text.replace(/\[https?:\/\/[^\s\]]+\s+([^\]]+)\]/g, '$1');
    text = text.replace(/\[https?:\/\/[^\s\]]+\]/g, '');

    // 10. Convert Wikitext headers to Markdown headers
    text = text.replace(/^[ \t]*======\s*(.*?)\s*======[ \t]*$/gm, '###### $1');
    text = text.replace(/^[ \t]*=====\s*(.*?)\s*=====[ \t]*$/gm, '##### $1');
    text = text.replace(/^[ \t]*====\s*(.*?)\s*====[ \t]*$/gm, '#### $1');
    text = text.replace(/^[ \t]*===\s*(.*?)\s*===[ \t]*$/gm, '### $1');
    text = text.replace(/^[ \t]*==\s*(.*?)\s*==[ \t]*$/gm, '## $1');

    // 11. Convert bold/italic wiki syntax ('''bold''' -> **bold**, ''italic'' -> *italic*)
    text = text.replace(/'''(.*?)'''/g, '**$1**');
    text = text.replace(/''(.*?)''/g, '*$1*');

    // 12. Strip section trailing markers like "See also", "References", "External links"
    const unwantedSections = [
      '## See also',
      '## References',
      '## External links',
      '## Further reading',
      '## Notes',
      '## Sources',
    ];
    for (const section of unwantedSections) {
      const idx = text.indexOf(section);
      if (idx !== -1) {
        text = text.slice(0, idx);
      }
    }

    // 13. Normalize whitespace and paragraph breaks
    text = text
      .replace(/\r\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();

    // 14. Inject Line 1 provenance comment header
    const cleanSlug = title.replace(/\s+/g, '_');
    const header = `// wikipedia/${cleanSlug}.md\n# ${title}\n\n`;

    return `${header}${text}`.trim();
  }
}
