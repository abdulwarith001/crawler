import { Transformer } from './transformer.js';

/**
 * DomainExtractor responsibility:
 * Extracts the canonical domain hostname from a record URL (e.g. "https://react.dev/reference" -> "react.dev").
 */
export class DomainExtractor implements Transformer<any> {
  readonly name = 'DomainExtractor';

  transform(record: any): any {
    if (!record.url || typeof record.url !== 'string') {
      return record;
    }

    try {
      const urlObj = new URL(record.url);
      const domain = urlObj.hostname.replace(/^www\./, '');

      return {
        ...record,
        domain,
      };
    } catch {
      return record;
    }
  }
}
