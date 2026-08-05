import { Transformer } from './transformer.js';

/**
 * AuthorNormalizer responsibility:
 * Standardizes author strings by stripping "By " or "Posted by " prefixes.
 */
export class AuthorNormalizer implements Transformer<any> {
  readonly name = 'AuthorNormalizer';

  transform(record: any): any {
    if (!record.author || typeof record.author !== 'string') {
      return record;
    }

    let cleanAuthor = record.author.trim();
    cleanAuthor = cleanAuthor.replace(/^(by|posted by|written by)\s+/i, '');

    return {
      ...record,
      author: cleanAuthor,
    };
  }
}
