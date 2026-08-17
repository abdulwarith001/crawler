import type { BookChapter } from '../../../plugins/books/types/index.js';
import type { ParsedBookContent } from './textParser.js';

export class MarkdownParser {
  static parse(rawMarkdown: string, fallbackTitle?: string): ParsedBookContent {
    const text = rawMarkdown.replace(/\r\n/g, '\n').trim();

    let title: string | undefined = fallbackTitle;
    let author: string | undefined;

    // Check for YAML frontmatter
    let contentToProcess = text;
    if (text.startsWith('---')) {
      const closingIndex = text.indexOf('\n---', 3);
      if (closingIndex !== -1) {
        const frontmatter = text.slice(3, closingIndex);
        contentToProcess = text.slice(closingIndex + 4).trim();

        const titleMatch = frontmatter.match(/title:\s*["']?([^"'\n]+)["']?/i);
        if (titleMatch) title = titleMatch[1].trim();

        const authorMatch = frontmatter.match(/author:\s*["']?([^"'\n]+)["']?/i);
        if (authorMatch) author = authorMatch[1].trim();
      }
    }

    // If no title from frontmatter, check top # heading
    if (!title || title === fallbackTitle) {
      const topHeadingMatch = contentToProcess.match(/^#\s+(.+)$/m);
      if (topHeadingMatch) {
        title = topHeadingMatch[1].trim();
      }
    }

    // Split on actual Markdown headings present in the source
    const sectionSplitRegex = /(?=^#{1,3}\s+.+$)/gm;
    const parts = contentToProcess.split(sectionSplitRegex).map((p) => p.trim()).filter((p) => p.length > 0);

    const sections: BookChapter[] = [];

    if (parts.length <= 1) {
      // Unsectioned markdown text — never invent fake section boundaries
      sections.push({ content: contentToProcess });
    } else {
      for (const part of parts) {
        const headingMatch = part.match(/^#{1,3}\s+(.+)$/m);
        const headingTitle = headingMatch ? headingMatch[1].trim() : undefined;
        sections.push({
          title: headingTitle,
          content: part,
        });
      }
    }

    return {
      title,
      author,
      chapters: sections.length > 0 ? sections : [{ content: contentToProcess }],
      fullText: contentToProcess,
    };
  }
}
