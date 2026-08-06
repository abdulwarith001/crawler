import crypto from 'node:crypto';
import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * ExactHashStrategy Subsystem (Stage 1):
 * Hashes raw text payload using SHA-256 for instant O(1) exact duplicate detection.
 */
export class ExactHashStrategy implements DedupStrategy {
  public readonly name = 'ExactHashStrategy';
  public readonly stage = 1;
  private readonly seenHashes = new Map<string, string>(); // SHA-256 hash -> documentId

  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc || !doc.text) {
      return { isDuplicate: false };
    }

    const hash = crypto.createHash('sha256').update(doc.text).digest('hex');
    const existingDocId = this.seenHashes.get(hash);

    if (existingDocId) {
      return {
        isDuplicate: true,
        strategyName: this.name,
        duplicateOfId: existingDocId,
        signature: hash,
        similarityScore: 1.0,
      };
    }

    this.seenHashes.set(hash, doc.id);
    return { isDuplicate: false, signature: hash };
  }

  public clear(): void {
    this.seenHashes.clear();
  }
}
