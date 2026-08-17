import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

export class DevDocsAdapter implements CorpusAdapter {
  public readonly plugin = 'devdocs';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'devdocs';
  }

  public transform(record: any): CorpusDocument {
    const meta = record.metadata || {};
    const title = record.title || meta.name || 'DevDocs Documentation';

    return {
      id: record.id || `devdocs-${meta.slug || 'unknown'}-${Date.now()}`,
      source: 'devdocs',
      plugin: this.plugin,
      title,
      language: 'English',
      text: record.text || '',
      metadata: {
        ...meta,
        technology: record.technology || meta.name || meta.slug,
        slug: meta.slug,
        path: meta.path,
        release: meta.release,
        version: record.version || meta.version,
        attribution: meta.attribution,
        homeUrl: meta.homeUrl,
        sourceCodeUrl: meta.sourceCodeUrl,
        estimatedTokens: meta.estimatedTokens || Math.ceil((record.text?.length || 0) / 4),
      },
    };
  }
}
