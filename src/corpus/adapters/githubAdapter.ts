import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * GitHubAdapter Subsystem:
 * Normalizes validated GitHub repository and file records into Universal CorpusDocument schema.
 */
export class GitHubAdapter implements CorpusAdapter {
  public readonly plugin = 'github';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'github' || typeof record?.repository === 'string';
  }

  public transform(record: any): CorpusDocument {
    const repo = record.repository || record.repo || '';
    const title = record.title || (repo ? `${repo} - ${record.path || 'file'}` : 'GitHub Source');
    const language = record.language || record.metadata?.language;

    return {
      id: record.id || `github-${Date.now()}`,
      source: 'github',
      plugin: this.plugin,
      title,
      language,
      text: record.text || record.content || '',
      metadata: {
        ...(record.metadata || {}),
        repository: repo,
        license: record.license || record.metadata?.license,
        path: record.path,
      },
    };
  }
}
