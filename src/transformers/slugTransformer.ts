import { Transformer } from './transformer.js';

/**
 * SlugTransformer responsibility:
 * Generates URL-friendly slug identifiers from record titles or model names.
 */
export class SlugTransformer implements Transformer<any> {
  readonly name = 'SlugTransformer';

  transform(record: any): any {
    const sourceText = record.title || record.model;
    if (!sourceText || typeof sourceText !== 'string') {
      return record;
    }

    const slug = sourceText
      .toLowerCase()
      .trim()
      .replace(/[^a-z0-9\s-]/g, '')
      .replace(/\s+/g, '-')
      .replace(/-+/g, '-');

    return {
      ...record,
      slug,
    };
  }
}
