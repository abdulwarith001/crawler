import crypto from 'node:crypto';
import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * CodeSimilarityStrategy Subsystem (Stage 5):
 * Source-agnostic code structural similarity strategy.
 * Normalizes code syntax structures (replacing variable identifiers with $VAR, strings with "$STR", numbers with $NUM)
 * to detect code clones across any corpus document containing code.
 */
export class CodeSimilarityStrategy implements DedupStrategy {
  public readonly name = 'CodeSimilarityStrategy';
  public readonly stage = 5;

  private readonly seenCodeHashes = new Map<string, string>(); // Structural Hash -> documentId

  /**
   * Fast microsecond evaluator for code structure.
   * Samples up to 1000 chars using charCodeAt to avoid regex array allocations.
   */
  private isCodeContent(text: string): boolean {
    if (!text || text.length < 30) return false;
    let codeSymbolCount = 0;
    const len = Math.min(text.length, 1000);
    for (let i = 0; i < len; i++) {
      const ch = text.charCodeAt(i);
      // { } ( ) ; = > < + - * /
      if (
        ch === 123 || ch === 125 || ch === 40 || ch === 41 ||
        ch === 59 || ch === 61 || ch === 62 || ch === 60 ||
        ch === 43 || ch === 45 || ch === 42 || ch === 47
      ) {
        codeSymbolCount++;
        if (codeSymbolCount >= 4) return true;
      }
    }
    return false;
  }

  /**
   * Normalizes code tokens into abstract structural placeholders.
   */
  public normalizeCodeStructure(text: string): string {
    const sample = text.length > 5000 ? text.slice(0, 5000) : text;
    return sample
      // Replace string literals with "__STR__" (linear non-backtracking)
      .replace(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'/g, '"__STR__"')
      // Replace numeric literals with __NUM__
      .replace(/\b\d+(\.\d+)?\b/g, '__NUM__')
      // Normalize variable/function identifiers (excluding common language keywords)
      .replace(/\b(?!function|const|let|var|return|if|else|for|while|class|import|export|from|public|private|static|async|await|try|catch|__STR__|__NUM__)\b[a-zA-Z_]\w*\b/g, '__VAR__')
      .replace(/\s+/g, ' ')
      .trim();
  }

  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc || !doc.text || !this.isCodeContent(doc.text)) {
      return { isDuplicate: false };
    }

    const normalizedCode = this.normalizeCodeStructure(doc.text);
    if (!normalizedCode || normalizedCode.length < 15) {
      return { isDuplicate: false };
    }

    const codeHash = crypto.createHash('sha256').update(normalizedCode).digest('hex');
    const existingDocId = this.seenCodeHashes.get(codeHash);

    if (existingDocId) {
      return {
        isDuplicate: true,
        strategyName: this.name,
        duplicateOfId: existingDocId,
        signature: codeHash,
        similarityScore: 0.95,
      };
    }

    this.seenCodeHashes.set(codeHash, doc.id);
    return { isDuplicate: false, signature: codeHash };
  }

  public clear(): void {
    this.seenCodeHashes.clear();
  }
}
