import { StrategyRegistry } from '../strategies/strategyRegistry.js';
import { QualityScorer } from './qualityScorer.js';
import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';

export interface DedupProcessResult {
  accepted: boolean;
  checkResult: DedupCheckResult;
  documentToKeep: CorpusDocument;
}

/**
 * DedupEngine Subsystem:
 * Core execution engine that evaluates CorpusDocument items against the strategy chain,
 * applying QualityScorer to select the highest-quality version when duplicate clusters are detected.
 */
export class DedupEngine {
  // Document ID -> quality score
  private readonly indexedDocumentScores = new Map<string, number>();

  constructor(
    private readonly registry: StrategyRegistry,
    private readonly qualityScorer: QualityScorer
  ) {}

  /**
   * Processes an incoming document through the strategy chain and quality scorer.
   *
   * @param doc Incoming CorpusDocument
   * @returns DedupProcessResult
   */
  public processDocument(doc: CorpusDocument): DedupProcessResult {
    if (!doc) {
      return {
        accepted: false,
        checkResult: { isDuplicate: true },
        documentToKeep: doc,
      };
    }

    const checkResult = this.registry.checkAndIndex(doc);

    if (!checkResult.isDuplicate) {
      const score = this.qualityScorer.scoreDocument(doc);
      this.indexedDocumentScores.set(doc.id, score);
      return {
        accepted: true,
        checkResult,
        documentToKeep: doc,
      };
    }

    // Document is a duplicate of a previously indexed document
    const previousDocId = checkResult.duplicateOfId;
    if (previousDocId) {
      const previousScore = this.indexedDocumentScores.get(previousDocId);
      if (previousScore !== undefined) {
        const currentScore = this.qualityScorer.scoreDocument(doc);
        if (currentScore > previousScore) {
          // Incoming document is higher quality; update score index
          this.indexedDocumentScores.set(previousDocId, currentScore);
          return {
            accepted: true,
            checkResult,
            documentToKeep: doc,
          };
        }
      }
    }

    return {
      accepted: false,
      checkResult,
      documentToKeep: doc,
    };
  }

  public clear(): void {
    this.indexedDocumentScores.clear();
    this.registry.clear();
  }
}
