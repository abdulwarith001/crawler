import { Transformer } from './transformer.js';

/**
 * PowerCategoryTransformer responsibility:
 * Classifies generators into power capacity tiers based on numerical power output in kilowatts.
 * Tiers: < 2kW ("Portable"), 2kW - 7kW ("Home Backup"), > 7kW ("Commercial / Heavy Duty").
 */
export class PowerCategoryTransformer implements Transformer<any> {
  readonly name = 'PowerCategoryTransformer';

  transform(record: any): any {
    const kw = record.power_kw;
    if (typeof kw !== 'number' || isNaN(kw)) {
      return record;
    }

    let power_category = 'General';
    if (kw < 2.0) {
      power_category = 'Portable';
    } else if (kw <= 7.0) {
      power_category = 'Home Backup';
    } else {
      power_category = 'Commercial / Heavy Duty';
    }

    return {
      ...record,
      power_category,
    };
  }
}
