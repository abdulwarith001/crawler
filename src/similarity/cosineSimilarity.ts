import { Similarity } from '../types/search.js';

/**
 * CosineSimilarity responsibility:
 * Computes the cosine of the angle between two n-dimensional numerical vectors.
 */
export class CosineSimilarity implements Similarity {
  readonly name = 'CosineSimilarity';

  score(a: number[], b: number[]): number {
    if (!a || !b || a.length === 0 || b.length === 0) {
      return 0;
    }

    if (a.length !== b.length) {
      throw new Error(`Vector dimension mismatch: vector A has ${a.length} dims, vector B has ${b.length} dims.`);
    }

    let dotProduct = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
      const valA = a[i];
      const valB = b[i];

      dotProduct += valA * valB;
      normA += valA * valA;
      normB += valB * valB;
    }

    const magnitudeA = Math.sqrt(normA);
    const magnitudeB = Math.sqrt(normB);

    if (magnitudeA === 0 || magnitudeB === 0) {
      return 0; // Prevent divide by zero NaN
    }

    const similarity = dotProduct / (magnitudeA * magnitudeB);

    // Clamp score between -1.0 and +1.0 due to floating point precision
    return Math.max(-1.0, Math.min(1.0, similarity));
  }
}
