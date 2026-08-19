import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * SimHashStrategy Subsystem (Stage 3):
 * Generates 64-bit SimHash feature fingerprints over word shingles.
 * Uses 4-block Multi-Index Partitioning (Pigeonhole Principle) for sub-millisecond O(1) near-duplicate candidate lookup.
 */
export class SimHashStrategy implements DedupStrategy {
  public readonly name = 'SimHashStrategy';
  public readonly stage = 3;

  // 4 Multi-Index 16-bit Block Hash Tables: blockIndex (0..3) -> Map<16-bit blockValue, Set<docId>>
  // 8 Multi-Index 8-bit Block Hash Tables: blockIndex (0..7) -> Map<8-bit blockValue, Set<docId>>
  private readonly blockTables: Array<Map<number, Set<string>>> = Array.from(
    { length: 8 },
    () => new Map()
  );

  // Map of indexed document fingerprints: docId -> fingerprint
  private readonly docFingerprints = new Map<string, bigint>();

  constructor(
    private readonly maxHammingDistance = 3,
    private readonly shingleSize = 5
  ) {}

  /**
   * Generates a 64-bit FNV-1a hash for a string token/shingle.
   */
  private fnv1a64(str: string): bigint {
    let hash = 0xcbf29ce484222325n;
    const prime = 0x100000001b3n;

    for (let i = 0; i < str.length; i++) {
      hash ^= BigInt(str.charCodeAt(i));
      hash = (hash * prime) & 0xffffffffffffffffn;
    }
    return hash;
  }

  /**
   * Extracts eight 8-bit block partition values from a 64-bit SimHash.
   */
  private extractBlocks(fp: bigint): number[] {
    return [
      Number((fp >> 56n) & 0xffn),
      Number((fp >> 48n) & 0xffn),
      Number((fp >> 40n) & 0xffn),
      Number((fp >> 32n) & 0xffn),
      Number((fp >> 24n) & 0xffn),
      Number((fp >> 16n) & 0xffn),
      Number((fp >> 8n) & 0xffn),
      Number(fp & 0xffn),
    ];
  }

  /**
   * Computes 64-bit SimHash fingerprint for text content.
   */
  public computeSimHash(text: string): bigint {
    if (!text || !text.trim()) return 0n;

    const sample = text.length > 25000 ? text.slice(0, 25000) : text;
    const words = sample
      .toLowerCase()
      .replace(/[\s\W_]+/g, ' ')
      .trim()
      .split(/\s+/);

    if (words.length === 0) return 0n;

    // Create 1-word and 2-word shingles for insertion/deletion resilience
    const shingles: string[] = [];
    for (let i = 0; i < words.length; i++) {
      shingles.push(words[i]);
      if (i + 1 < words.length) {
        shingles.push(`${words[i]} ${words[i + 1]}`);
      }
    }

    // 64-bit weight vector
    const weights = new Array<number>(64).fill(0);

    for (const shingle of shingles) {
      const hash = this.fnv1a64(shingle);
      for (let bit = 0; bit < 64; bit++) {
        const bitVal = (hash >> BigInt(bit)) & 1n;
        weights[bit] += bitVal === 1n ? 1 : -1;
      }
    }

    // Binarize weights into 64-bit bigint
    let fingerprint = 0n;
    for (let bit = 0; bit < 64; bit++) {
      if (weights[bit] > 0) {
        fingerprint |= 1n << BigInt(bit);
      }
    }

    return fingerprint;
  }

  /**
   * Calculates bitwise Hamming distance between two 64-bit SimHash fingerprints.
   */
  public getHammingDistance(fp1: bigint, fp2: bigint): number {
    let xor = fp1 ^ fp2;
    let distance = 0;
    while (xor > 0n) {
      if ((xor & 1n) === 1n) distance++;
      xor >>= 1n;
    }
    return distance;
  }

  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc || !doc.text) {
      return { isDuplicate: false };
    }

    const fp = this.computeSimHash(doc.text);
    if (fp === 0n) {
      return { isDuplicate: false };
    }

    const blocks = this.extractBlocks(fp);
    const candidates = new Set<string>();

    // Query 8 multi-index block hash tables
    for (let b = 0; b < this.blockTables.length; b++) {
      const docsInBlock = this.blockTables[b].get(blocks[b]);
      if (docsInBlock) {
        for (const candidateId of docsInBlock) {
          candidates.add(candidateId);
        }
      }
    }

    // Check Hamming distance only for candidate documents
    for (const candidateId of candidates) {
      const candidateFp = this.docFingerprints.get(candidateId);
      if (candidateFp !== undefined) {
        const dist = this.getHammingDistance(fp, candidateFp);
        if (dist <= this.maxHammingDistance) {
          const similarityScore = Math.round((1 - dist / 64) * 100) / 100;
          return {
            isDuplicate: true,
            strategyName: this.name,
            duplicateOfId: candidateId,
            signature: fp.toString(16),
            similarityScore,
          };
        }
      }
    }

    // Index unique document across the 8 block tables
    this.docFingerprints.set(doc.id, fp);
    for (let b = 0; b < this.blockTables.length; b++) {
      let bucket = this.blockTables[b].get(blocks[b]);
      if (!bucket) {
        bucket = new Set<string>();
        this.blockTables[b].set(blocks[b], bucket);
      }
      bucket.add(doc.id);
    }

    return { isDuplicate: false, signature: fp.toString(16) };
  }

  public clear(): void {
    for (let b = 0; b < this.blockTables.length; b++) {
      this.blockTables[b].clear();
    }
    this.docFingerprints.clear();
  }
}
