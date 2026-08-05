import { Document, Chunker } from '../types/embedding.js';

export interface ParagraphChunkerConfig {
  maxChunkLength?: number; // Max characters per chunk (default: 2000)
}

/**
 * ParagraphChunker responsibility:
 * Splits document text by natural paragraph breaks (\n\n).
 * Automatically sub-chunks oversized paragraphs to prevent context window overflow in local Ollama models.
 */
export class ParagraphChunker implements Chunker {
  readonly name = 'ParagraphChunker';
  private maxChunkLength: number;

  constructor(config: ParagraphChunkerConfig = {}) {
    this.maxChunkLength = config.maxChunkLength ?? 2000;
  }

  chunk(document: Document): Document[] {
    if (!document.text || !document.text.trim()) {
      return [document];
    }

    const rawParagraphs = document.text
      .split(/\r?\n\s*\r?\n/)
      .map((p) => p.trim())
      .filter((p) => p.length > 0);

    const validParagraphs: string[] = [];

    // Safety check: Sub-chunk paragraphs that exceed maxChunkLength
    for (const para of rawParagraphs) {
      if (para.length <= this.maxChunkLength) {
        validParagraphs.push(para);
      } else {
        // Sliding sub-chunking for oversized paragraphs
        const step = this.maxChunkLength - 100;
        for (let i = 0; i < para.length; i += step) {
          const sub = para.slice(i, i + this.maxChunkLength).trim();
          if (sub.length > 0) {
            validParagraphs.push(sub);
          }
          if (i + this.maxChunkLength >= para.length) break;
        }
      }
    }

    if (validParagraphs.length <= 1) {
      const textToUse = validParagraphs[0] || document.text.slice(0, this.maxChunkLength);
      return [
        {
          ...document,
          text: textToUse,
          metadata: {
            ...document.metadata,
            chunk_index: 1,
            total_chunks: 1,
          },
        },
      ];
    }

    return validParagraphs.map((paraText, index) => ({
      id: `${document.id}-${index + 1}`,
      text: paraText,
      metadata: {
        ...document.metadata,
        parent_id: document.id,
        chunk_index: index + 1,
        total_chunks: validParagraphs.length,
      },
    }));
  }
}
