import { CorpusDocument } from '../../corpus/types/index.js';

/**
 * QualityScorer Subsystem:
 * Fully source-agnostic quality scoring engine for Universal CorpusDocument objects.
 * Never checks plugin-specific names or hardcodes GitHub/source-specific properties.
 */
export class QualityScorer {
  /**
   * Calculates a numerical quality score for a CorpusDocument based on text richness,
   * vocabulary diversity, and generic metadata density.
   *
   * @param doc Universal CorpusDocument payload
   * @returns Quality score number
   */
  public scoreDocument(doc: CorpusDocument): number {
    if (!doc || !doc.text) return 0;

    let score = 0;
    const text = doc.text.trim();
    if (!text) return 0;

    // 1. Text Length & Word Count Heuristic (up to 50 points)
    const words = text.split(/\s+/);
    const wordCount = words.length;
    score += Math.min(wordCount, 500) / 10; // Max 50 points for 500+ words

    // 2. Vocabulary Diversity Heuristic (up to 20 points)
    if (wordCount > 10) {
      const uniqueWords = new Set(words.map((w) => w.toLowerCase()));
      const typeTokenRatio = uniqueWords.size / wordCount; // TTR
      score += Math.round(typeTokenRatio * 20 * 100) / 100;
    }

    // 3. Universal Structural Attributes (up to 15 points)
    if (doc.title && doc.title.trim()) score += 5;
    if (doc.language && doc.language !== 'Unknown') score += 5;
    if (doc.id) score += 5;

    // 4. Generic Metadata Density (up to 15 points)
    const meta = doc.metadata || {};
    const metaKeys = Object.keys(meta);
    score += Math.min(metaKeys.length * 3, 15);

    // 5. Generic Numeric Popularity/Rating Boost
    // Evaluates any numeric quality signal (e.g. stars, score, upvotes, views, rating, downloads)
    for (const key of metaKeys) {
      const val = meta[key];
      if (typeof val === 'number' && val > 0) {
        score += Math.min(Math.log10(val + 1) * 2, 10);
        break; // Only apply boost once for primary numeric metric
      }
    }

    return Math.round(score * 100) / 100;
  }

  /**
   * Compares two documents and returns the superior one based on quality score.
   *
   * @param docA First CorpusDocument
   * @param docB Second CorpusDocument
   * @returns Superior CorpusDocument
   */
  public selectBestDocument(docA: CorpusDocument, docB: CorpusDocument): CorpusDocument {
    const scoreA = this.scoreDocument(docA);
    const scoreB = this.scoreDocument(docB);

    if (scoreB > scoreA) {
      return docB;
    }
    return docA;
  }
}
