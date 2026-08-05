import { SearchResultFormatter } from './searchResultFormatter.js';
import { SearchResult, SearchStats } from '../types/search.js';

/**
 * JsonFormatter responsibility:
 * Formats search results as pretty-printed JSON.
 */
export class JsonFormatter implements SearchResultFormatter {
  readonly name = 'JsonFormatter';

  format(results: SearchResult[], stats?: SearchStats): string {
    const formatted = results.map((res) => ({
      score: Number(res.score.toFixed(4)),
      text: res.text,
      metadata: res.metadata,
    }));

    return JSON.stringify(formatted, null, 2);
  }
}
