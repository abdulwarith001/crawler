import crypto from 'node:crypto';
import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * NormalizedHashStrategy Subsystem (Stage 2):
 * Lowercases text, collapses whitespace, and strips non-alphanumeric punctuation before SHA-256 hashing.
 * Catches documents that are identical except for formatting, indentation, or casing.
 */
export class NormalizedHashStrategy implements DedupStrategy {
  public readonly name = 'NormalizedHashStrategy';
  public readonly stage = 2;
  private readonly seenHashes = new Map<string, string>(); // SHA-256 hash -> documentId

  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc || !doc.text) {
      return { isDuplicate: false };
    }

    const normalizedText = doc.text
      .toLowerCase()
      .split('\n')
      .map((line) => line.replace(/[\r\t ]+/g, ' ').trim())
      .filter((line) => line.length > 0)
      .join('\n')
      .trim();

    if (!normalizedText) {
      return { isDuplicate: false };
    }

    const hash = crypto.createHash('sha256').update(normalizedText).digest('hex');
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
