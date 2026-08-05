import { Transformer } from './transformer.js';

/**
 * SummaryExcerptTransformer responsibility:
 * Generates a clean 150-character preview snippet (excerpt) from article text content.
 */
export class SummaryExcerptTransformer implements Transformer<any> {
  readonly name = 'SummaryExcerptTransformer';

  transform(record: any): any {
    if (!record.content || typeof record.content !== 'string') {
      return record;
    }

    const cleanText = record.content.replace(/\s+/g, ' ').trim();
    let excerpt = cleanText;

    if (excerpt.length > 150) {
      excerpt = excerpt.slice(0, 147).trim() + '...';
    }

    return {
      ...record,
      excerpt,
    };
  }
}
