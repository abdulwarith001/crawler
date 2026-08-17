import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * WikipediaAdapter Subsystem:
 * Normalizes validated Wikipedia article records into Universal CorpusDocument schema.
 */
export class WikipediaAdapter implements CorpusAdapter {
  public readonly plugin = 'wikipedia';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'wikipedia' || src === 'wiki' || src === 'wikipedia_dump';
  }

  public transform(record: any): CorpusDocument {
    const title = record.title || record.article?.title || 'Wikipedia Article';
    const url = record.url || record.article?.url || record.metadata?.url;

    return {
      id: record.id || `wiki-${Date.now()}`,
      source: 'wikipedia',
      plugin: this.plugin,
      title,
      language: record.language || record.article?.language || 'en',
      text: record.text || record.content || '',
      metadata: {
        ...(record.metadata || {}),
        url,
        revision: record.revision || record.metadata?.revision,
      },
    };
  }
}
