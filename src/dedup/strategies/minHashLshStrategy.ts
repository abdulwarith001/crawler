import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

interface IndexedDocMinHash {
  docId: string;
  signature: number[];
}

/**
 * MinHashLshStrategy Subsystem (Stage 4):
 * Generates K=64 MinHash permutation signatures over token shingles and indexes them into
 * Locality Sensitive Hashing (LSH) band buckets to detect near-duplicate documents (>80% Jaccard similarity) in O(N) time.
 */
export class MinHashLshStrategy implements DedupStrategy {
  public readonly name = 'MinHashLshStrategy';
  public readonly stage = 4;

  private readonly numHashes: number;
  private readonly bands: number;
  private readonly rowsPerBand: number;
  private readonly jaccardThreshold: number;
  private readonly shingleSize: number;

  private readonly hashCoefficientsA: number[];
  private readonly hashCoefficientsB: number[];
  private readonly primeM = 4294967291; // Large prime ~ 2^32

  // LSH Buckets: BucketKey (bandIndex:hash) -> set of docIds
  private readonly lshBuckets = new Map<string, Set<string>>();

  // Indexed document signatures: docId -> signature
  private readonly docSignatures = new Map<string, number[]>();

  constructor(
    jaccardThreshold = 0.8,
    numHashes = 64,
    bands = 16,
    shingleSize = 5
  ) {
    this.jaccardThreshold = jaccardThreshold;
    this.numHashes = numHashes;
    this.bands = bands;
    this.rowsPerBand = Math.floor(numHashes / bands);
    this.shingleSize = shingleSize;

    // Generate deterministic pseudo-random linear hash coefficients (a * x + b) % M
    this.hashCoefficientsA = [];
    this.hashCoefficientsB = [];
    for (let i = 0; i < this.numHashes; i++) {
      this.hashCoefficientsA.push((1 + (i * 10007)) % (this.primeM - 1));
      this.hashCoefficientsB.push((7 + (i * 20011)) % (this.primeM - 1));
    }
  }

  /**
   * Hashes string shingle into 32-bit unsigned integer using FNV-1a.
   */
  private fnv1a32(str: string): number {
    let hash = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      hash ^= str.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
    return hash >>> 0;
  }

  /**
   * Generates K MinHash signature vector for document text.
   */
  public computeMinHashSignature(text: string): number[] {
    if (!text || !text.trim()) return [];

    const sample = text.length > 25000 ? text.slice(0, 25000) : text;
    const words = sample
      .toLowerCase()
      .replace(/[\s\W_]+/g, ' ')
      .trim()
      .split(/\s+/);

    if (words.length === 0) return [];

    // Create k-shingles
    const shingles: string[] = [];
    const k = Math.min(this.shingleSize, words.length);
    for (let i = 0; i <= words.length - k; i++) {
      shingles.push(words.slice(i, i + k).join(' '));
    }

    if (shingles.length === 0) {
      shingles.push(words.join(' '));
    }

    // MinHash Permutation Signatures
    const signature = new Array<number>(this.numHashes).fill(Infinity);

    for (const shingle of shingles) {
      const shingleHash = this.fnv1a32(shingle);
      for (let i = 0; i < this.numHashes; i++) {
        const a = this.hashCoefficientsA[i];
        const b = this.hashCoefficientsB[i];
        const permuted = (Math.imul(a, shingleHash) + b) % this.primeM >>> 0;
        if (permuted < signature[i]) {
          signature[i] = permuted;
        }
      }
    }

    return signature;
  }

  /**
   * Estimates Jaccard similarity between two MinHash signature vectors.
   */
  public estimateJaccardSimilarity(sigA: number[], sigB: number[]): number {
    if (!sigA || !sigB || sigA.length !== sigB.length || sigA.length === 0) {
      return 0;
    }

    let matchCount = 0;
    for (let i = 0; i < sigA.length; i++) {
      if (sigA[i] === sigB[i]) {
        matchCount++;
      }
    }

    return matchCount / sigA.length;
  }

  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc || !doc.text) {
      return { isDuplicate: false };
    }

    const signature = this.computeMinHashSignature(doc.text);
    if (signature.length === 0) {
      return { isDuplicate: false };
    }

    // Find LSH candidate matching doc IDs
    const candidateDocIds = new Set<string>();
    const bandBucketKeys: string[] = [];

    for (let band = 0; band < this.bands; band++) {
      const startRow = band * this.rowsPerBand;
      const endRow = startRow + this.rowsPerBand;
      const bandValues = signature.slice(startRow, endRow).join(',');
      const bucketKey = `b${band}:${this.fnv1a32(bandValues)}`;

      bandBucketKeys.push(bucketKey);

      const existingDocsInBucket = this.lshBuckets.get(bucketKey);
      if (existingDocsInBucket) {
        for (const existingId of existingDocsInBucket) {
          candidateDocIds.add(existingId);
        }
      }
    }

    // Check candidate document signatures
    for (const candidateId of candidateDocIds) {
      const candidateSig = this.docSignatures.get(candidateId);
      if (candidateSig) {
        const jaccard = this.estimateJaccardSimilarity(signature, candidateSig);
        if (jaccard >= this.jaccardThreshold) {
          return {
            isDuplicate: true,
            strategyName: this.name,
            duplicateOfId: candidateId,
            similarityScore: Math.round(jaccard * 100) / 100,
          };
        }
      }
    }

    // Index unique document
    this.docSignatures.set(doc.id, signature);
    for (const bucketKey of bandBucketKeys) {
      let bucket = this.lshBuckets.get(bucketKey);
      if (!bucket) {
        bucket = new Set<string>();
        this.lshBuckets.set(bucketKey, bucket);
      }
      bucket.add(doc.id);
    }

    return { isDuplicate: false };
  }

  public clear(): void {
    this.lshBuckets.clear();
    this.docSignatures.clear();
  }
}
