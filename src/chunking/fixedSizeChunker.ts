import { Document, Chunker } from '../types/embedding.js';

export interface FixedSizeChunkerConfig {
  chunkSize?: number; // Target character length per chunk (default: 500)
  overlap?: number;   // Overlap character length between chunks (default: 50)
}

/**
 * FixedSizeChunker responsibility:
 * Splits long document text into fixed-length character chunks with configurable overlap.
 */
export class FixedSizeChunker implements Chunker {
  readonly name = 'FixedSizeChunker';
  private chunkSize: number;
  private overlap: number;

  constructor(config: FixedSizeChunkerConfig = {}) {
    this.chunkSize = config.chunkSize ?? 500;
    this.overlap = config.overlap ?? 50;

    if (this.overlap >= this.chunkSize) {
      throw new Error('Overlap must be strictly less than chunkSize');
    }
  }

  chunk(document: Document): Document[] {
    const text = document.text ? document.text.trim() : '';

    if (text.length <= this.chunkSize) {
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
    const step = this.chunkSize - this.overlap;
    let index = 0;

    for (let start = 0; start < text.length; start += step) {
      const end = Math.min(start + this.chunkSize, text.length);
      const chunkText = text.slice(start, end).trim();

      if (chunkText.length > 0) {
        index++;
        chunks.push({
          id: `${document.id}-${index}`,
          text: chunkText,
          metadata: {
            ...document.metadata,
            parent_id: document.id,
            chunk_index: index,
          },
        });
      }

      if (end >= text.length) {
        break;
      }
    }

    // Set total_chunks on all generated chunks
    return chunks.map((c) => ({
      ...c,
      metadata: {
        ...c.metadata,
        total_chunks: chunks.length,
      },
    }));
  }
}
