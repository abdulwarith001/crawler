import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * StrategyRegistry Subsystem:
 * Manages an ordered execution chain of deduplication strategies sorted by stage order (Stage 1..5).
 * Runs each document through the strategy chain in order.
 */
export class StrategyRegistry {
  private readonly strategies: DedupStrategy[] = [];

  /**
   * Registers a new deduplication strategy.
   * Sorts strategies by stage priority (Stage 1 -> Stage 5).
   *
   * @param strategy DedupStrategy instance
   */
  public registerStrategy(strategy: DedupStrategy): void {
    if (!strategy || !strategy.name) return;
    this.strategies.push(strategy);
    this.strategies.sort((a, b) => a.stage - b.stage);
  }

  /**
   * Evaluates document against all registered strategies in stage order.
   * Stops at the first matching strategy that flags the document as a duplicate.
   *
   * @param doc Universal CorpusDocument payload
   * @returns DedupCheckResult object
   */
  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc) {
      return { isDuplicate: false };
    }

    for (const strategy of this.strategies) {
      try {
        const result = strategy.checkAndIndex(doc);
        if (result.isDuplicate) {
          return result;
        }
      } catch {
        // Continue evaluating next strategies in chain
      }
    }

    return { isDuplicate: false };
  }

  /**
   * Returns list of registered strategy names.
   */
  public getRegisteredStrategies(): string[] {
    return this.strategies.map((s) => s.name);
  }

  /**
   * Resets internal index state across all registered strategies.
   */
  public clear(): void {
    for (const strategy of this.strategies) {
      try {
        strategy.clear();
      } catch {
        // Ignore
      }
    }
  }
}
