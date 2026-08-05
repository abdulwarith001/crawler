import { describe, it, expect } from 'vitest';
import type { Document, VectorDocument, DocumentAdapter, Chunker, EmbeddingProvider } from '../src/types/embedding.js';

describe('Embedding Engine Domain Contracts', () => {
  it('should construct a valid Document object', () => {
    const doc: Document = {
      id: 'doc-001',
      text: 'Building a local embedding pipeline in TypeScript',
      metadata: { author: 'Developer', category: 'AI' },
    };

    expect(doc.id).toBe('doc-001');
    expect(doc.text).toContain('local embedding pipeline');
    expect(doc.metadata.category).toBe('AI');
  });

  it('should construct a valid VectorDocument object', () => {
    const vecDoc: VectorDocument = {
      id: 'doc-001-chunk-1',
      text: 'Building a local embedding pipeline',
      embedding: [0.012, -0.42, 0.91],
      metadata: { source: 'article-001' },
    };

    expect(vecDoc.embedding.length).toBe(3);
    expect(vecDoc.embedding[0]).toBeCloseTo(0.012);
  });

  it('should satisfy DocumentAdapter interface contract', () => {
    const mockAdapter: DocumentAdapter<{ title: string; body: string }> = {
      toDocument(record) {
        return {
          id: 'test-1',
          text: `${record.title}\n${record.body}`,
          metadata: { title: record.title },
        };
      },
    };

    const doc = mockAdapter.toDocument({ title: 'Hello', body: 'World' });
    expect(doc.text).toBe('Hello\nWorld');
  });

  it('should satisfy Chunker interface contract', () => {
    const mockChunker: Chunker = {
      name: 'TestChunker',
      chunk(doc) {
        return [doc];
      },
    };

    expect(mockChunker.name).toBe('TestChunker');
  });

  it('should satisfy EmbeddingProvider interface contract', () => {
    const mockProvider: EmbeddingProvider = {
      name: 'MockOllamaProvider',
      model: 'nomic-embed-text',
      async embed(text) {
        return [0.1, 0.2, 0.3];
      },
    };

    expect(mockProvider.model).toBe('nomic-embed-text');
  });
});
