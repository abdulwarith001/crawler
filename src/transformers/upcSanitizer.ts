import { Transformer } from './transformer.js';

/**
 * UpcSanitizer responsibility:
 * Sanitizes UPC/EAN barcode strings by stripping non-alphanumeric symbols and whitespace.
 */
export class UpcSanitizer implements Transformer<any> {
  readonly name = 'UpcSanitizer';

  transform(record: any): any {
    if (!record.upc || typeof record.upc !== 'string') {
      return record;
    }

    const cleanUpc = record.upc.replace(/[^a-zA-Z0-9]/g, '').trim();

    return {
      ...record,
      upc: cleanUpc,
    };
  }
}
