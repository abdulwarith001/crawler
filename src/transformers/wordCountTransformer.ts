import { Transformer } from './transformer.js';

/**
 * WordCountTransformer responsibility:
 * Computes exact word count and character count metrics for article text content.
 */
export class WordCountTransformer implements Transformer<any> {
  readonly name = 'WordCountTransformer';

  transform(record: any): any {
    if (!record.content || typeof record.content !== 'string') {
      return record;
    }

    const trimmed = record.content.trim();
    const word_count = trimmed ? trimmed.split(/\s+/).filter(Boolean).length : 0;
    const character_count = trimmed.length;

    return {
      ...record,
      word_count,
      character_count,
    };
  }
}
