import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

export class CommonCrawlAdapter implements CorpusAdapter {
  public readonly plugin = 'commoncrawl';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'commoncrawl' || src === 'cc';
  }

  public transform(record: any): CorpusDocument {
    const rawText = record.text || record.content || '';
    const wordCount = record.metadata?.wordCount || rawText.split(/\s+/).filter(Boolean).length;
    const tokenCount = record.metadata?.estimatedTokens || Math.max(1, Math.round(rawText.length / 4));
    const url = record.url || record.metadata?.url || '';

    return {
      id: record.id || `cc-${Date.now()}`,
      source: 'commoncrawl',
      plugin: this.plugin,
      title: record.title || url || 'Common Crawl Document',
      language: 'English',
      text: rawText,
      metadata: {
        ...(record.metadata || {}),
        url,
        crawlId: record.crawlId || record.metadata?.crawlId,
        textHash: record.textHash || record.metadata?.textHash,
        qualityScore: record.qualityScore ?? record.metadata?.qualityScore,
        crawledAt: record.metadata?.crawledAt,
        wordCount,
        tokenCount,
        shardFile: record.metadata?.shardFile,
      },
    };
  }
}
