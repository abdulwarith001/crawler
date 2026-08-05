/**
 * Core Domain Models & Interfaces for the Local Embedding Engine
 */

/**
 * Normalized document representation suitable for text chunking and vector embedding.
 */
export interface Document {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
}

/**
 * Output document enriched with a numerical vector embedding.
 */
export interface VectorDocument {
  id: string;
  text: string;
  embedding: number[];
  metadata: Record<string, unknown>;
}

/**
 * Converts domain-specific dataset records into normalized Document objects.
 */
export interface DocumentAdapter<T = Record<string, unknown>> {
  toDocument(record: T): Document;
}

/**
 * Strategy interface for splitting long documents into smaller embeddable chunks.
 */
export interface Chunker {
  readonly name: string;
  chunk(document: Document): Document[];
}

/**
 * Abstraction for embedding providers (e.g. Ollama local provider).
 */
export interface EmbeddingProvider {
  readonly name: string;
  readonly model: string;
  embed(text: string): Promise<number[]>;
}

/**
 * Configuration required to run the EmbeddingEngine pipeline.
 */
export interface EmbeddingEngineConfig<T = Record<string, unknown>> {
  input: string;
  output: string;
  provider: EmbeddingProvider;
  adapter: DocumentAdapter<T>;
  chunker: Chunker;
  cachePath?: string;
}

/**
 * Execution metrics for embedding pipeline sessions.
 */
export interface EmbeddingStats {
  totalRecordsRead: number;
  totalDocumentsCreated: number;
  totalChunksCreated: number;
  cacheHits: number;
  cacheMisses: number;
  outputPath: string;
}
