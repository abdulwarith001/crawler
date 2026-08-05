import { Transformer } from './transformer.js';

/**
 * PowerTransformer responsibility:
 * Parses string power specifications (e.g., "3.5KW", "6000W", "16.0KVA")
 * into normalized numerical values (power_watts and power_kw).
 */
export class PowerTransformer implements Transformer<any> {
  readonly name = 'PowerTransformer';

  transform(record: any): any {
    if (!record.power || typeof record.power !== 'string') {
      return record;
    }

    const raw = record.power.trim();
    const match = raw.match(/^([\d.]+)\s*(KW|KVA|W|WATTS|KVA|KWA)$/i);

    if (!match) {
      return record;
    }

    const value = parseFloat(match[1]);
    const unit = match[2].toUpperCase();

    let watts = value;

    if (unit === 'KW' || unit === 'KVA' || unit === 'KWA') {
      watts = value * 1000;
    }

    return {
      ...record,
      power_watts: watts,
      power_kw: parseFloat((watts / 1000).toFixed(2)),
    };
  }
}
