import { Transformer } from './transformer.js';

/**
 * ReadingTimeTransformer responsibility:
 * Calculates estimated reading time in minutes based on article content word count (assuming 200 wpm).
 */
export class ReadingTimeTransformer implements Transformer<any> {
  readonly name = 'ReadingTimeTransformer';

  transform(record: any): any {
    if (!record.content || typeof record.content !== 'string') {
      return record;
    }

    const words = record.content.trim().split(/\s+/).filter(Boolean).length;
    const reading_time_minutes = Math.max(1, Math.ceil(words / 200));

    return {
      ...record,
      reading_time_minutes,
    };
  }
}
