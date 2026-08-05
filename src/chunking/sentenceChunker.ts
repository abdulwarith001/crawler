import { Document, Chunker } from '../types/embedding.js';

export interface SentenceChunkerConfig {
  sentencesPerChunk?: number; // Number of sentences per chunk (default: 3)
}

/**
 * SentenceChunker responsibility:
 * Splits long document text by sentence boundaries (.!?), grouping sentences into chunks.
 */
export class SentenceChunker implements Chunker {
  readonly name = 'SentenceChunker';
  private sentencesPerChunk: number;

  constructor(config: SentenceChunkerConfig = {}) {
    this.sentencesPerChunk = config.sentencesPerChunk ?? 3;
  }

  chunk(document: Document): Document[] {
    const text = document.text ? document.text.trim() : '';

    if (!text) {
      return [document];
    }

    // Match sentence endings followed by whitespace
    const sentences = text
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);

    if (sentences.length <= this.sentencesPerChunk) {
      return [
        {
          ...document,
          metadata: {
            ...document.metadata,
            chunk_index: 1,
            total_chunks: 1,
          },
        },
      ];
    }

    const chunks: Document[] = [];
    let currentBatch: string[] = [];
    let chunkIndex = 0;

    for (let i = 0; i < sentences.length; i++) {
      currentBatch.push(sentences[i]);

      if (currentBatch.length === this.sentencesPerChunk || i === sentences.length - 1) {
        chunkIndex++;
        chunks.push({
          id: `${document.id}-${chunkIndex}`,
          text: currentBatch.join(' '),
          metadata: {
            ...document.metadata,
            parent_id: document.id,
            chunk_index: chunkIndex,
          },
        });
        currentBatch = [];
      }
    }

    return chunks.map((c) => ({
      ...c,
      metadata: {
        ...c.metadata,
        total_chunks: chunks.length,
      },
    }));
  }
}
