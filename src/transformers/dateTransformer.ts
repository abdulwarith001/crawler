import { Transformer } from './transformer.js';

/**
 * DateTransformer responsibility:
 * Standardizes heterogeneous date strings (e.g. "August 4, 2026", "04 Aug 2026", "Posted on Aug 3")
 * into canonical ISO date strings ("2026-08-04").
 */
export class DateTransformer implements Transformer<any> {
  readonly name = 'DateTransformer';

  transform(record: any): any {
    const rawDate = record.publishedAt || record.published || record.date;
    if (!rawDate || typeof rawDate !== 'string') {
      return record;
    }

    let dateStr = rawDate.trim().replace(/^(posted on|published on|date:)\s+/i, '');

    // If missing 4-digit year (e.g. "Aug 3"), append current year so JS doesn't fallback to 2001
    if (!/\d{4}/.test(dateStr)) {
      const currentYear = new Date().getFullYear();
      dateStr = `${dateStr} ${currentYear}`;
    }

    const parsedDate = new Date(dateStr);
    if (isNaN(parsedDate.getTime())) {
      return record;
    }

    const year = parsedDate.getFullYear();
    const month = String(parsedDate.getMonth() + 1).padStart(2, '0');
    const day = String(parsedDate.getDate()).padStart(2, '0');
    const formattedDate = `${year}-${month}-${day}`;

    return {
      ...record,
      publishedAt: formattedDate,
    };
  }
}
