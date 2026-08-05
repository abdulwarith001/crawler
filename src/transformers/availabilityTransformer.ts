import { Transformer } from './transformer.js';

/**
 * AvailabilityTransformer responsibility:
 * Parses textual availability status (e.g. "In stock (22 available)", "Out of stock")
 * into structured fields: in_stock (boolean) and stock_quantity (number | null).
 */
export class AvailabilityTransformer implements Transformer<any> {
  readonly name = 'AvailabilityTransformer';

  transform(record: any): any {
    if (!record.availability || typeof record.availability !== 'string') {
      return record;
    }

    const raw = record.availability.trim().toLowerCase();
    const in_stock = raw.includes('in stock') || raw.includes('available');

    let stock_quantity: number | null = null;
    const match = raw.match(/\((\d+)\s*available\)/);
    if (match) {
      stock_quantity = parseInt(match[1], 10);
    }

    return {
      ...record,
      in_stock,
      stock_quantity,
    };
  }
}
