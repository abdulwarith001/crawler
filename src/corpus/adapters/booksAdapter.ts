import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * BooksAdapter Subsystem:
 * Normalizes validated Book records into Universal CorpusDocument schema
 * with 100% fullText content preservation.
 */
export class BooksAdapter implements CorpusAdapter {
  public readonly plugin = 'books';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || record?.type || '').toLowerCase();
    return src === 'books' || src === 'book';
  }

  public transform(record: any): CorpusDocument {
    const title = record.title || 'Untitled Book';
    const text = record.fullText || record.text || '';

    return {
      id: record.id || `book-${Date.now()}`,
      source: 'books',
      plugin: this.plugin,
      title,
      language: record.language || 'en',
      text,
      metadata: {
        ...(record.metadata || {}),
        author: record.author || record.metadata?.author,
        format: record.format || record.metadata?.format,
        rawSha256: record.metadata?.rawSha256,
        contentSha256: record.metadata?.contentSha256,
        chapterCount: record.metadata?.chapterCount,
        wordCount: record.metadata?.wordCount,
        characterCount: record.metadata?.characterCount,
      },
    };
  }
}
