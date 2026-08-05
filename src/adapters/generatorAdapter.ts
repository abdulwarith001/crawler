import { Document, DocumentAdapter } from '../types/embedding.js';

/**
 * GeneratorAdapter responsibility:
 * Converts cleaned generator equipment dataset records into normalized Document objects.
 */
export class GeneratorAdapter implements DocumentAdapter<any> {
  toDocument(record: any): Document {
    const id = record.model || record.slug || record.url || `generator-${Math.random().toString(36).slice(2, 9)}`;
    const brand = record.brand || '';
    const model = record.model || '';
    const fuel = record.fuel || '';
    const powerKw = record.power_kw ? `${record.power_kw}kW` : '';
    const type = record.type || '';

    const parts = [
      brand || model ? `Generator: ${brand} ${model}`.trim() : null,
      type ? `Type: ${type}` : null,
      fuel ? `Fuel Type: ${fuel}` : null,
      powerKw ? `Power Output: ${powerKw}` : null,
    ].filter(Boolean);

    return {
      id,
      text: parts.join('\n'),
      metadata: {
        brand: record.brand || '',
        model: record.model || '',
        fuel: record.fuel || '',
        power_kw: record.power_kw ?? null,
        url: record.url || '',
      },
    };
  }
}
