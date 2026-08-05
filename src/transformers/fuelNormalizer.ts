import { Transformer } from './transformer.js';

/**
 * FuelNormalizer responsibility:
 * Standardizes fuel type strings into canonical casing (e.g. "gasoline"/"petrol" -> "Petrol", "lpg" -> "LPG").
 */
export class FuelNormalizer implements Transformer<any> {
  readonly name = 'FuelNormalizer';

  transform(record: any): any {
    if (!record.fuel || typeof record.fuel !== 'string') {
      return record;
    }

    const raw = record.fuel.trim().toLowerCase();
    let normalized = record.fuel;

    if (raw.includes('petrol') || raw.includes('gasoline')) {
      normalized = 'Petrol';
    } else if (raw.includes('diesel')) {
      normalized = 'Diesel';
    } else if (raw.includes('lpg')) {
      normalized = 'LPG';
    } else if (raw.includes('dual')) {
      normalized = 'Dual Fuel';
    }

    return {
      ...record,
      fuel: normalized,
    };
  }
}
