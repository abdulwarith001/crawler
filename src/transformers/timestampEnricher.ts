import { Transformer } from './transformer.js';

/**
 * TimestampEnricher responsibility:
 * Attaches a processedAt ISO timestamp to every record indicating when transformation occurred.
 */
export class TimestampEnricher implements Transformer<any> {
  readonly name = 'TimestampEnricher';

  transform(record: any): any {
    return {
      ...record,
      processedAt: new Date().toISOString(),
    };
  }
}
