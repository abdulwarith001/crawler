import { SearchResultFormatter } from './searchResultFormatter.js';
import { SearchResult, SearchStats } from '../types/search.js';

/**
 * CliFormatter responsibility:
 * Formats search results into clean, human-readable terminal output.
 */
export class CliFormatter implements SearchResultFormatter {
  readonly name = 'CliFormatter';

  format(results: SearchResult[], stats?: SearchStats): string {
    if (!results || results.length === 0) {
      return '\nNo matching documents found.\n';
    }

    const lines: string[] = [];

    lines.push('\n================================================');

    results.forEach((res, index) => {
      const meta = res.metadata || {};
      const title =
        (meta.title as string) ||
        (meta.heading as string) ||
        (meta.parent_id as string) ||
        res.id;

      const scoreFormatted = res.score.toFixed(3);

      lines.push(`\n${index + 1}. ${title}`);
      lines.push(`\nScore: ${scoreFormatted}`);
      lines.push(`\n${res.text.trim()}`);

      if (meta.tags && Array.isArray(meta.tags) && meta.tags.length > 0) {
        lines.push(`\nTags:\n${meta.tags.join(', ')}`);
      } else if (meta.category) {
        lines.push(`\nCategory:\n${meta.category}`);
      }

      if (meta.url || meta.source) {
        const sourceUrl = (meta.url as string) || (meta.source as string);
        lines.push(`\nSource:\n${sourceUrl}`);
      }

      lines.push('\n================================================');
    });

    return lines.join('\n');
  }
}
