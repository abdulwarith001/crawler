import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * StackOverflowAdapter Subsystem:
 * Normalizes validated Stack Overflow Q&A threads into Universal CorpusDocument schema.
 */
export class StackOverflowAdapter implements CorpusAdapter {
  public readonly plugin = 'stackoverflow';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'stackoverflow' || src === 'stack';
  }

  public transform(record: any): CorpusDocument {
    const title = record.title || 'Stack Overflow Question';
    const url = record.url || record.link || record.metadata?.url;
    const tags = record.tags || record.metadata?.tags || [];
    const author = record.author || record.owner?.display_name || record.metadata?.author;
    const createdAt = record.creation_date ? new Date(record.creation_date * 1000).toISOString() : record.metadata?.createdAt;

    return {
      id: record.id || `stack-${Date.now()}`,
      source: 'stackoverflow',
      plugin: this.plugin,
      title,
      language: record.language || 'Markdown',
      text: record.text || record.body || '',
      metadata: {
        ...(record.metadata || {}),
        url,
        author,
        tags,
        createdAt,
        score: record.score ?? record.metadata?.score,
      },
    };
  }
}
