import { SearchResult } from '../types/search.js';

export interface Deduplicator {
  deduplicate(results: SearchResult[]): SearchResult[];
}

/**
 * DocumentDeduplicator responsibility:
 * Diversifies search results by keeping only the single highest-scoring chunk
 * for each unique parent document (identified by metadata.parent_id, url, or slug).
 */
export class DocumentDeduplicator implements Deduplicator {
  deduplicate(results: SearchResult[]): SearchResult[];
  deduplicate(results: SearchResult[], enabled: boolean = true): SearchResult[] {
    if (!results || results.length === 0 || !enabled) {
      return results;
    }

    const seenDocumentKeys = new Set<string>();
    const diversifiedResults: SearchResult[] = [];

    for (const result of results) {
      const meta = result.metadata || {};

      // Determine unique document key from metadata hierarchy
      const docKey =
        (meta.parent_id as string) ||
        (meta.url as string) ||
        (meta.slug as string) ||
        (meta.source as string) ||
        result.id;

      if (!seenDocumentKeys.has(docKey)) {
        seenDocumentKeys.add(docKey);
        diversifiedResults.push(result);
      }
    }

    return diversifiedResults;
  }
}
