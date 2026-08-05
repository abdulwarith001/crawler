import { Document, DocumentAdapter } from '../types/embedding.js';

/**
 * ArticleAdapter responsibility:
 * Converts cleaned article dataset records into normalized Document objects.
 */
export class ArticleAdapter implements DocumentAdapter<any> {
  toDocument(record: any): Document {
    const id = record.slug || record.id || record.url || `article-${Math.random().toString(36).slice(2, 9)}`;
    const title = record.title || '';
    const content = record.content || '';
    const text = title ? `${title}\n\n${content}` : content;

    return {
      id,
      text: text.trim(),
      metadata: {
        title: record.title || '',
        author: record.author || 'Anonymous',
        publishedAt: record.publishedAt || '',
        tags: Array.isArray(record.tags) ? record.tags : [],
        url: record.url || '',
        domain: record.domain || '',
        reading_time_minutes: record.reading_time_minutes ?? null,
      },
    };
  }
}
