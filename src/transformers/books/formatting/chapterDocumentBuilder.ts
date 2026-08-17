import type { ExtractedBook, TransformedBookDocument } from '../../../plugins/books/types/index.js';

export class ChapterDocumentBuilder {
  static build(extracted: ExtractedBook): TransformedBookDocument {
    const fullText = extracted.fullText;
    const words = fullText.trim().split(/\s+/).filter((w) => w.length > 0);
    const wordCount = words.length;
    const characterCount = fullText.length;
    const estimatedTokens = Math.ceil(characterCount / 4);

    return {
      id: extracted.id,
      type: 'book',
      title: extracted.metadata.title || 'Untitled Book',
      author: extracted.metadata.author,
      language: extracted.metadata.language || 'en',
      format: extracted.metadata.format,
      fullText,
      metadata: {
        rawSha256: extracted.provenance.rawSha256,
        contentSha256: extracted.metadata.contentSha256,
        estimatedTokens,
        chapterCount: extracted.chapters.length,
        wordCount,
        characterCount,
        sourceType: extracted.provenance.sourceType,
        sourceUrl: extracted.provenance.sourceUrl,
        sourcePath: extracted.provenance.sourcePath,
        retrievedAt: extracted.provenance.retrievedAt,
      },
    };
  }
}
