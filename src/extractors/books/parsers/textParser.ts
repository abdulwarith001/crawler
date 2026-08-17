import type { BookChapter } from '../../../plugins/books/types/index.js';
import { IllustrationHandler } from '../cleaners/illustrationHandler.js';

export interface ParsedBookContent {
  title?: string;
  author?: string;
  language?: string;
  chapters: BookChapter[];
  fullText: string;
}

export class TextParser {
  static parse(rawText: string, fallbackTitle?: string): ParsedBookContent {
    const raw = rawText.replace(/\r\n/g, '\n').trim();
    const text = IllustrationHandler.processTextMarkers(raw);

    // 1. Extract metadata from early lines if detectable
    const { title, author, bodyText } = this.extractHeaderMetadata(text, fallbackTitle);

    // 2. Identify actual document sections without inventing artificial boundaries
    const chapters = this.splitIntoSections(bodyText);

    // 3. Assemble unified fullText preserving original sequence
    const fullText = this.buildFullText(title, author, chapters);

    return {
      title,
      author,
      chapters,
      fullText,
    };
  }

  private static extractHeaderMetadata(
    text: string,
    fallbackTitle?: string
  ): { title?: string; author?: string; bodyText: string } {
    const lines = text.split('\n');
    let title: string | undefined = fallbackTitle;
    let author: string | undefined;
    let headerEndLine = 0;

    const maxHeaderScan = Math.min(lines.length, 30);
    for (let i = 0; i < maxHeaderScan; i++) {
      const line = lines[i].trim();

      const titleMatch = line.match(/^Title:\s*(.+)$/i);
      if (titleMatch && !title) {
        title = titleMatch[1].trim();
        headerEndLine = Math.max(headerEndLine, i + 1);
        continue;
      }

      const authorMatch = line.match(/^Author:\s*(.+)$/i);
      if (authorMatch && !author) {
        author = authorMatch[1].trim();
        headerEndLine = Math.max(headerEndLine, i + 1);
        continue;
      }

      // If we hit any structural section boundary, break header scan
      if (this.isSectionHeading(line)) {
        break;
      }
    }

    const bodyLines = lines.slice(headerEndLine);
    const bodyText = bodyLines.join('\n').trim();

    return { title, author, bodyText: bodyText.length > 0 ? bodyText : text };
  }

  private static isSectionHeading(line: string): boolean {
    return /^(?:TITLE\s+PAGE|COPYRIGHT|DEDICATION|PREFACE|FOREWORD|INTRODUCTION|PROLOGUE|TABLE\s+OF\s+CONTENTS|CONTENTS|PART|VOLUME|BOOK|CHAPTER|CANTO|ACT|SCENE|SECTION|APPENDIX|GLOSSARY|BIBLIOGRAPHY|NOTES|REFERENCES|EPILOGUE|AFTERWORD|COLOPHON|INDEX)\b/i.test(
      line.trim()
    );
  }

  private static splitIntoSections(text: string): BookChapter[] {
    // Regex matching actual structural headings present in the source text
    const sectionRegex = /(?:^|\n\n+)(?=(?:TITLE\s+PAGE|COPYRIGHT|DEDICATION|PREFACE|FOREWORD|INTRODUCTION|PROLOGUE|TABLE\s+OF\s+CONTENTS|CONTENTS|PART|VOLUME|BOOK|CHAPTER|CANTO|ACT|SCENE|SECTION|APPENDIX|GLOSSARY|BIBLIOGRAPHY|NOTES|REFERENCES|EPILOGUE|AFTERWORD|COLOPHON|INDEX)\b)/gi;

    const parts = text.split(sectionRegex).map((p) => p.trim()).filter((p) => p.length > 0);

    if (parts.length <= 1) {
      // Unsectioned body text — never invent an artificial title or chapter boundary
      return [{ content: text }];
    }

    const sections: BookChapter[] = [];
    for (const part of parts) {
      const lines = part.split('\n');
      const firstLine = lines[0].trim();

      if (this.isSectionHeading(firstLine)) {
        const content = lines.slice(1).join('\n').trim();
        sections.push({
          title: firstLine,
          content: content.length > 0 ? content : firstLine,
        });
      } else {
        // Part without an explicit section heading: preserve content as-is without inventing a title
        sections.push({
          content: part,
        });
      }
    }

    return sections.length > 0 ? sections : [{ content: text }];
  }

  private static buildFullText(title?: string, author?: string, sections: BookChapter[] = []): string {
    const blocks: string[] = [];

    if (title) {
      blocks.push(`# ${title}`);
    }
    if (author) {
      blocks.push(`*By ${author}*`);
    }

    for (const sec of sections) {
      if (sec.title && (!title || sec.title.toLowerCase() !== title.toLowerCase())) {
        blocks.push(`## ${sec.title}`);
      }
      if (sec.content && sec.content.trim().length > 0) {
        blocks.push(sec.content);
      }
    }

    return blocks.join('\n\n').trim();
  }
}
