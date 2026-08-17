import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

/**
 * RedditAdapter Subsystem:
 * Normalizes validated Reddit pre-training and SFT records into Universal CorpusDocument schema.
 */
export class RedditAdapter implements CorpusAdapter {
  public readonly plugin = 'reddit';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'reddit';
  }

  public transform(record: any): CorpusDocument {
    const title = record.title || 'Reddit Discussion';
    const url = record.url || record.metadata?.url;

    return {
      id: record.id || `reddit-${Date.now()}`,
      source: 'reddit',
      plugin: this.plugin,
      title,
      language: 'English',
      text: record.text || record.content || '',
      metadata: {
        ...(record.metadata || {}),
        subreddit: record.subreddit || record.metadata?.subreddit,
        url,
        score: record.metadata?.score ?? record.score,
        numComments: record.metadata?.numComments ?? record.numComments,
        compositeQualityScore: record.metadata?.compositeQualityScore,
      },
    };
  }
}
