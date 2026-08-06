import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * DocsAdapter Subsystem:
 * Normalizes validated documentation page records into Universal CorpusDocument schema.
 */
export class DocsAdapter implements CorpusAdapter {
  public readonly plugin = 'documentation';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'documentation' || src === 'doc' || src === 'docs';
  }

  public transform(record: any): CorpusDocument {
    const title = record.title || record.page?.title || 'Documentation Page';
    const url = record.url || record.page?.url || record.metadata?.url;

    return {
      id: record.id || `doc-${Date.now()}`,
      source: 'documentation',
      plugin: this.plugin,
      title,
      language: record.language || 'Markdown',
      text: record.text || record.content || '',
      metadata: {
        ...(record.metadata || {}),
        url,
        category: record.category || record.metadata?.category,
      },
    };
  }
}
