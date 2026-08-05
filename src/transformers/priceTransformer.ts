import { Transformer } from './transformer.js';

/**
 * PriceTransformer responsibility:
 * Converts currency-formatted price strings (e.g. "£51.77", "₦420,000", "$1,200")
 * into normalized floating-point numbers and ISO currency codes.
 */
export class PriceTransformer implements Transformer<any> {
  readonly name = 'PriceTransformer';

  transform(record: any): any {
    if (!record.price || typeof record.price !== 'string') {
      return record;
    }

    const raw = record.price.trim();

    // Detect currency symbol or code
    let currency = 'USD';
    if (raw.includes('£')) currency = 'GBP';
    else if (raw.includes('₦') || raw.toUpperCase().includes('NGN')) currency = 'NGN';
    else if (raw.includes('€')) currency = 'EUR';
    else if (raw.includes('$')) currency = 'USD';

    // Strip non-numeric characters except decimal point
    const numericString = raw.replace(/[^0-9.]/g, '');
    const numericPrice = parseFloat(numericString);

    if (isNaN(numericPrice)) {
      return record;
    }

    return {
      ...record,
      price: numericPrice,
      currency,
    };
  }
}
