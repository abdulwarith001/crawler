import { Transformer } from './transformer.js';

/**
 * BrandTransformer responsibility:
 * Standardizes brand strings into clean Title Casing (e.g., "FIRMAN" -> "Firman", "HONDA" -> "Honda").
 */
export class BrandTransformer implements Transformer<any> {
  readonly name = 'BrandTransformer';

  transform(record: any): any {
    if (!record.brand || typeof record.brand !== 'string') {
      return record;
    }

    const trimmed = record.brand.trim();
    const lower = trimmed.toLowerCase();
    const capitalized = lower.charAt(0).toUpperCase() + lower.slice(1);

    return {
      ...record,
      brand: capitalized,
    };
  }
}
