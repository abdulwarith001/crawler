import { Transformer } from './transformer.js';

/**
 * TagNormalizer responsibility:
 * Cleans, lowercases, deduplicates, and strips leading '#' symbols from tag arrays.
 */
export class TagNormalizer implements Transformer<any> {
  readonly name = 'TagNormalizer';

  transform(record: any): any {
    if (!Array.isArray(record.tags)) {
      return record;
    }

    const cleanedTags: string[] = [];

    for (const tag of record.tags) {
      if (typeof tag === 'string') {
        const clean = tag.replace(/^#/, '').trim().toLowerCase();
        if (clean && !cleanedTags.includes(clean)) {
          cleanedTags.push(clean);
        }
      }
    }

    return {
      ...record,
      tags: cleanedTags,
    };
  }
}
