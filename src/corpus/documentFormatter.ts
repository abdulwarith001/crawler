import { TextCleaner } from './textCleaner.js';

export interface DocumentFormatterOptions {
  cleaner?: TextCleaner;
  delimiter?: string;
}

/**
 * DocumentFormatter responsibility:
 * Converts any generic JSON record into structured, clean natural text blocks for GPT pre-training.
 */
export class DocumentFormatter {
  private cleaner: TextCleaner;
  private delimiter: string;

  constructor(options: DocumentFormatterOptions = {}) {
    this.cleaner = options.cleaner ?? new TextCleaner();
    this.delimiter = options.delimiter ?? '==================================================';
  }

  formatDocument(record: Record<string, unknown>): string | null {
    if (!record || typeof record !== 'object') {
      return null;
    }

    // 1. Detect Title Field
    const titleRaw =
      (record.title as string) ||
      (record.name as string) ||
      (record.heading as string) ||
      (record.subject as string);

    // 2. Detect Content/Body Field
    const contentRaw =
      (record.content as string) ||
      (record.body as string) ||
      (record.text as string) ||
      (record.description as string) ||
      (record.summary as string) ||
      (record.chapterText as string);

    const cleanContent = contentRaw ? this.cleaner.clean(contentRaw) : '';
    if (!cleanContent || cleanContent.length < 30) {
      return null; // Skip non-informative / empty records
    }

    const cleanTitle = titleRaw ? this.cleaner.clean(titleRaw) : '';

    // 3. Detect Tags / Categories Field
    let tagsList: string[] = [];
    if (Array.isArray(record.tags)) {
      tagsList = record.tags.map((t) => String(t).trim()).filter((t) => t.length > 0);
    } else if (Array.isArray(record.category)) {
      tagsList = record.category.map((t) => String(t).trim()).filter((t) => t.length > 0);
    } else if (typeof record.category === 'string') {
      tagsList = [record.category.trim()];
    } else if (typeof record.tags === 'string') {
      tagsList = [record.tags.trim()];
    }

    // 4. Construct Natural Language Training Block
    const lines: string[] = [];

    if (cleanTitle) {
      lines.push(`Title: ${cleanTitle}`);
    }

    if (tagsList.length > 0) {
      lines.push('\nTags:');
      tagsList.forEach((tag) => lines.push(tag));
    }

    lines.push('\nContent:');
    lines.push(cleanContent);
    lines.push(`\n${this.delimiter}\n`);

    return lines.join('\n');
  }
}
