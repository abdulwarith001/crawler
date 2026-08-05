import { describe, it, expect } from 'vitest';
import { ParagraphChunker } from '../src/chunking/paragraphChunker.js';
import { FixedSizeChunker } from '../src/chunking/fixedSizeChunker.js';
import { SentenceChunker } from '../src/chunking/sentenceChunker.js';
import { Document } from '../src/types/embedding.js';

describe('Text Chunking Strategies', () => {
  const sampleDoc: Document = {
    id: 'article-001',
    text: 'Paragraph one provides background info.\n\nParagraph two details the methodology.\n\nParagraph three summarizes the results.',
    metadata: { title: 'Sample Article' },
  };

  describe('ParagraphChunker', () => {
    it('should split text by double newlines into distinct paragraph documents', () => {
      const chunker = new ParagraphChunker();
      const chunks = chunker.chunk(sampleDoc);

      expect(chunks.length).toBe(3);
      expect(chunks[0].id).toBe('article-001-1');
      expect(chunks[0].text).toBe('Paragraph one provides background info.');
      expect(chunks[0].metadata.chunk_index).toBe(1);
      expect(chunks[0].metadata.total_chunks).toBe(3);
      expect(chunks[2].id).toBe('article-001-3');
    });

    it('should return a single chunk for short single-paragraph documents', () => {
      const chunker = new ParagraphChunker();
      const shortDoc: Document = { id: 'short-1', text: 'Single line text.', metadata: {} };
      const chunks = chunker.chunk(shortDoc);

      expect(chunks.length).toBe(1);
      expect(chunks[0].id).toBe('short-1');
      expect(chunks[0].metadata.total_chunks).toBe(1);
    });
  });

  describe('FixedSizeChunker', () => {
    it('should split long text into sliding window character chunks with overlap', () => {
      const chunker = new FixedSizeChunker({ chunkSize: 50, overlap: 10 });
      const longDoc: Document = {
        id: 'long-1',
        text: 'A'.repeat(120),
        metadata: {},
      };

      const chunks = chunker.chunk(longDoc);

      expect(chunks.length).toBeGreaterThan(1);
      expect(chunks[0].id).toBe('long-1-1');
      expect(chunks[0].text.length).toBeLessThanOrEqual(50);
      expect(chunks[0].metadata.total_chunks).toBe(chunks.length);
    });

    it('should throw an error if overlap is greater than or equal to chunkSize', () => {
      expect(() => new FixedSizeChunker({ chunkSize: 50, overlap: 50 })).toThrow();
    });
  });

  describe('SentenceChunker', () => {
    it('should group sentences into chunks according to sentencesPerChunk config', () => {
      const chunker = new SentenceChunker({ sentencesPerChunk: 2 });
      const doc: Document = {
        id: 'sentences-1',
        text: 'First sentence here. Second sentence here. Third sentence here. Fourth sentence here.',
        metadata: {},
      };

      const chunks = chunker.chunk(doc);

      expect(chunks.length).toBe(2);
      expect(chunks[0].text).toBe('First sentence here. Second sentence here.');
      expect(chunks[1].text).toBe('Third sentence here. Fourth sentence here.');
      expect(chunks[0].metadata.total_chunks).toBe(2);
    });
  });
});
