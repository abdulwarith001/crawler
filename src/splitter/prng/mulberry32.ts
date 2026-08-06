/**
 * Mulberry32 32-bit deterministic Pseudo-Random Number Generator (PRNG).
 * Produces reproducible pseudo-random numbers between 0 (inclusive) and 1 (exclusive) given an integer seed.
 *
 * @param seed Integer seed value
 * @returns PRNG function returning float in [0, 1)
 */
export function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 8), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Performs an in-place Fisher-Yates shuffle over an array or TypedArray using Mulberry32 PRNG seed.
 * Guaranteed to be cross-platform deterministic.
 *
 * @param array Array or Uint32Array to shuffle in-place
 * @param seed Random seed integer
 * @returns Shuffled array
 */
export function deterministicShuffle<T extends ArrayLike<number> | any[]>(array: T, seed: number): T {
  const rng = createMulberry32(seed);
  const arr = array as any;
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const temp = arr[i];
    arr[i] = arr[j];
    arr[j] = temp;
  }
  return array;
}
