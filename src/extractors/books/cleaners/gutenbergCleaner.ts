/**
 * Project Gutenberg Boilerplate Cleaner.
 *
 * Isolated provenance cleaner. Only invoked when explicitly instructed by provenance metadata.
 * Strips standard legal/distribution preambles and footers while strictly preserving
 * legitimate author notes, footnotes, historical annotations, and book prose.
 */
export class GutenbergCleaner {
  static clean(text: string): string {
    let cleaned = text;

    // Standard Project Gutenberg Start Markers
    const startPatterns = [
      /\*\*\*\s*START OF TH(E|IS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*/i,
      /\*\*\*\s*START OF THIS PROJECT GUTENBERG[^*]*\*\*\*/i,
      /\*END\*THE SMALL PRINT! FOR PUBLIC DOMAIN EBOOKS[^*]*\*END\*/i,
      /<<THIS ELECTRONIC VERSION OF THE LEAVES OF GRASS[^*]*>>/i,
    ];

    for (const pattern of startPatterns) {
      const match = cleaned.match(pattern);
      if (match && match.index !== undefined) {
        // Strip everything before and including the start marker
        cleaned = cleaned.slice(match.index + match[0].length);
        break;
      }
    }

    // Standard Project Gutenberg End Markers
    const endPatterns = [
      /\*\*\*\s*END OF TH(E|IS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*/i,
      /\*\*\*\s*END OF THIS PROJECT GUTENBERG[^*]*\*\*\*/i,
      /End of (the )?Project Gutenberg('s)? EBook/i,
      /End of (the )?Project Gutenberg('s)? Etext/i,
      /\*\*\* END OF THE PROJECT GUTENBERG/i,
    ];

    for (const pattern of endPatterns) {
      const match = cleaned.match(pattern);
      if (match && match.index !== undefined) {
        // Strip everything from the end marker onward
        cleaned = cleaned.slice(0, match.index);
        break;
      }
    }

    return cleaned.trim();
  }
}
