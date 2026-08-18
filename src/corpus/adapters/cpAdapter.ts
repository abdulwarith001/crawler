import { CorpusAdapter } from './adapterInterface.js';
import { CorpusDocument } from '../types/index.js';

export class CompetitiveProgrammingAdapter implements CorpusAdapter {
  public readonly plugin = 'cp';

  public supports(record: any): boolean {
    const src = (record?.source || record?.plugin || '').toLowerCase();
    return src === 'cp' || src === 'cses' || src === 'cp-algorithms' || src === 'project-euler';
  }

  public transform(record: any): CorpusDocument {
    const rawText = record.text || record.content || '';
    const wordCount = record.metadata?.wordCount || rawText.split(/\s+/).filter(Boolean).length;
    const tokenCount = record.metadata?.estimatedTokens || Math.max(1, Math.round(rawText.length / 4));
    const url = record.url || record.metadata?.url || '';

    return {
      id: record.id || `cp-${Date.now()}`,
      source: 'cp',
      plugin: this.plugin,
      title: record.title || 'Algorithmic Problem',
      language: 'English',
      text: rawText,
      metadata: {
        ...(record.metadata || {}),
        category: record.category,
        difficulty: record.difficulty,
        url,
        wordCount,
        tokenCount,
      },
    };
  }
}
