import { describe, expect, it } from 'vitest';
import { createMulberry32, deterministicShuffle } from '../../src/splitter/prng/mulberry32.js';

describe('Mulberry32 PRNG & Deterministic Shuffle Subsystem', () => {
  it('should generate identical sequence for the same seed', () => {
    const rng1 = createMulberry32(42);
    const rng2 = createMulberry32(42);

    const seq1 = [rng1(), rng1(), rng1(), rng1()];
    const seq2 = [rng2(), rng2(), rng2(), rng2()];

    expect(seq1).toEqual(seq2);
  });

  it('should generate different sequence for different seed', () => {
    const rng1 = createMulberry32(42);
    const rng2 = createMulberry32(99);

    expect(rng1()).not.toEqual(rng2());
  });

  it('should deterministically shuffle array with seed', () => {
    const arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const arr2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    deterministicShuffle(arr1, 42);
    deterministicShuffle(arr2, 42);

    expect(arr1).toEqual(arr2);
    expect(arr1).not.toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  });

  it('should produce different shuffles for different seeds', () => {
    const arr1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const arr2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    deterministicShuffle(arr1, 42);
    deterministicShuffle(arr2, 100);

    expect(arr1).not.toEqual(arr2);
  });
});
