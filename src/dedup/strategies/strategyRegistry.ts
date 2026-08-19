import { CorpusDocument } from '../../corpus/types/index.js';
import { DedupCheckResult } from '../types/index.js';
import { DedupStrategy } from './dedupStrategyInterface.js';

/**
 * StrategyRegistry Subsystem:
 * Manages an ordered execution chain of deduplication strategies sorted by stage order (Stage 1..5).
 * Runs each document through the strategy chain in order.
 */
export class StrategyRegistry {
  private readonly globalStrategies: DedupStrategy[] = [];
  private readonly sourceStrategies = new Map<string, DedupStrategy[]>();

  /**
   * Registers a global cross-source strategy (e.g. ExactHash, NormalizedHash).
   *
   * @param strategy DedupStrategy instance
   */
  public registerGlobalStrategy(strategy: DedupStrategy): void {
    if (!strategy || !strategy.name) return;
    this.globalStrategies.push(strategy);
    this.globalStrategies.sort((a, b) => a.stage - b.stage);
  }

  /**
   * Backward-compatible alias for registering global strategies.
   */
  public registerStrategy(strategy: DedupStrategy): void {
    this.registerGlobalStrategy(strategy);
  }

  /**
   * Registers a domain-specific strategy applied within a specific source.
   *
   * @param source Source plugin name (e.g. 'github', 'reddit', 'documentation')
   * @param strategy DedupStrategy instance
   */
  public registerSourceStrategy(source: string, strategy: DedupStrategy): void {
    if (!source || !strategy || !strategy.name) return;
    const norm = source.toLowerCase().trim();
    if (!this.sourceStrategies.has(norm)) {
      this.sourceStrategies.set(norm, []);
    }
    const list = this.sourceStrategies.get(norm)!;
    list.push(strategy);
    list.sort((a, b) => a.stage - b.stage);
  }

  /**
   * Evaluates document against global cross-source strategies first, then domain-specific within-source strategies.
   *
   * @param doc Universal CorpusDocument payload
   * @returns DedupCheckResult object
   */
  public checkAndIndex(doc: CorpusDocument): DedupCheckResult {
    if (!doc) {
      return { isDuplicate: false };
    }

    // 1. Evaluate Cross-Source Global Strategies (Exact & Normalized)
    for (const strategy of this.globalStrategies) {
      try {
        const result = strategy.checkAndIndex(doc);
        if (result.isDuplicate) {
          return result;
        }
      } catch {
        // Continue evaluating next strategies
      }
    }

    // 2. Evaluate Domain-Specific Within-Source Strategies (SimHash, MinHash, AST)
    const source = (doc.source || doc.plugin || '').toLowerCase().trim();
    const domainStrats = this.sourceStrategies.get(source) || [];
    for (const strategy of domainStrats) {
      try {
        const result = strategy.checkAndIndex(doc);
        if (result.isDuplicate) {
          return result;
        }
      } catch {
        // Continue evaluating next strategies
      }
    }

    return { isDuplicate: false };
  }

  /**
   * Returns list of all registered strategy names across global and source tiers.
   */
  public getRegisteredStrategies(): string[] {
    const names = new Set<string>();
    for (const s of this.globalStrategies) names.add(s.name);
    for (const list of this.sourceStrategies.values()) {
      for (const s of list) names.add(s.name);
    }
    return Array.from(names);
  }

  /**
   * Resets internal index state across all registered strategies.
   */
  public clear(): void {
    for (const strategy of this.globalStrategies) {
      try {
        strategy.clear();
      } catch {
        // Ignore
      }
    }
    for (const list of this.sourceStrategies.values()) {
      for (const strategy of list) {
        try {
          strategy.clear();
        } catch {
          // Ignore
        }
      }
    }
  }
}
