import { Transformer } from './transformer.js';

const WORD_TO_RATING: Record<string, number> = {
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
};

/**
 * RatingTransformer responsibility:
 * Converts textual rating representations (e.g. "Three", "Five") into numeric 1-5 integers.
 */
export class RatingTransformer implements Transformer<any> {
  readonly name = 'RatingTransformer';

  transform(record: any): any {
    if (!record.rating || typeof record.rating !== 'string') {
      return record;
    }

    const lower = record.rating.trim().toLowerCase();
    const numericRating = WORD_TO_RATING[lower];

    if (numericRating === undefined) {
      return record;
    }

    return {
      ...record,
      rating_num: numericRating,
    };
  }
}
