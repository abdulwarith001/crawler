import { Transformer } from './transformer.js';

/**
 * ModelCleaner responsibility:
 * Cleans generator model codes by stripping trailing factory ID numbers or title suffixes
 * (e.g. "SPG3000-24" -> "SPG3000", "ECO12990ES-8" -> "ECO12990ES").
 */
export class ModelCleaner implements Transformer<any> {
  readonly name = 'ModelCleaner';

  transform(record: any): any {
    if (!record.model || typeof record.model !== 'string') {
      return record;
    }

    let cleaned = record.model.trim();

    // Strip trailing "-<id>" suffix if pattern is MODEL-NUMBER (e.g. SPG3000-24 -> SPG3000)
    cleaned = cleaned.replace(/-(\d{1,3})$/, '');

    return {
      ...record,
      model: cleaned,
    };
  }
}
