/**
 * Core Domain Models & Interfaces for the Generic Vector Search Engine
 */

/**
 * Embedded vector item loaded from dataset JSON files (*.embeddings.json).
 */
export interface VectorItem {
  id: string;
  text: string;
  embedding: number[];
  metadata: Record<string, unknown>;
}

/**
 * Result item returned after vector similarity calculation, ranking, and filtering.
 */
export interface SearchResult {
  id: string;
  score: number; // Similarity score (e.g. Cosine Similarity between -1.0 and +1.0)
  text: string;
  metadata: Record<string, unknown>;
}

/**
 * Strategy interface for vector similarity scoring algorithms (e.g. Cosine Similarity, Dot Product).
 */
export interface Similarity {
  readonly name: string;
  score(a: number[], b: number[]): number;
}

/**
 * Strategy interface for ranking scored search results.
 */
export interface Ranker {
  readonly name: string;
  rank(results: SearchResult[], topK?: number): SearchResult[];
}


/**
 * Strategy interface for metadata filtering.
 */
export interface MetadataFilter {
  filter(item: VectorItem, criteria: Record<string, unknown>): boolean;
}

/**
 * Configuration options required to execute a vector search query.
 */
export interface VectorSearchOptions {
  dataset: string;
  query: string;
  topK?: number;
  provider: {
    embed(text: string): Promise<number[]>;
  };
  filter?: Record<string, unknown>;
}

/**
 * Metrics and telemetry stats recorded during vector search execution.
 */
export interface SearchStats {
  totalVectorsLoaded: number;
  totalScored: number;
  searchTimeMs: number;
  topKReturned: number;
}
