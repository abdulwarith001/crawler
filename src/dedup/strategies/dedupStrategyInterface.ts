import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';

/**
 * Universal DedupStrategy Interface Contract.
 * Every deduplication strategy (ExactHash, NormalizedHash, SimHash, MinHash, CodeSimilarity) implements this contract.
 */
export interface DedupStrategy {
  readonly name: string;
  readonly stage: number;

  /**
   * Evaluates if a document is a duplicate against previously indexed documents.
   * If unique, indexes the document for future comparisons.
   *
   * @param doc Universal CorpusDocument payload
   * @returns DedupCheckResult object
   */
  checkAndIndex(doc: CorpusDocument): DedupCheckResult;

  /**
   * Resets internal index/state.
   */
  clear(): void;
}
