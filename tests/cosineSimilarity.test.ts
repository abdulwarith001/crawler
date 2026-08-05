import { describe, it, expect } from 'vitest';
import { CosineSimilarity } from '../src/similarity/cosineSimilarity.js';

describe('CosineSimilarity Algorithm', () => {
  const similarity = new CosineSimilarity();

  it('should return 1.0 for identical vectors', () => {
    const v1 = [0.1, 0.5, 0.9];
    const score = similarity.score(v1, v1);
    expect(score).toBeCloseTo(1.0);
  });

  it('should return 0.0 for orthogonal vectors', () => {
    const v1 = [1, 0];
    const v2 = [0, 1];
    const score = similarity.score(v1, v2);
    expect(score).toBeCloseTo(0.0);
  });

  it('should return -1.0 for opposite vectors', () => {
    const v1 = [1, 2, 3];
    const v2 = [-1, -2, -3];
    const score = similarity.score(v1, v2);
    expect(score).toBeCloseTo(-1.0);
  });

  it('should throw error for vector dimension mismatch', () => {
    const v1 = [1, 2, 3];
    const v2 = [1, 2];
    expect(() => similarity.score(v1, v2)).toThrow('Vector dimension mismatch');
  });

  it('should handle zero-magnitude vector safely without NaN', () => {
    const v1 = [0, 0, 0];
    const v2 = [1, 2, 3];
    expect(similarity.score(v1, v2)).toBe(0);
  });
});
