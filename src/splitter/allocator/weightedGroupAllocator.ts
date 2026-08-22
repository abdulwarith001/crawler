/**
 * WeightedGroupAllocator: Deterministic Heuristic Multi-Way Group Allocation Engine.
 * 
 * Partitions indivisible groups into TRAIN, VALIDATION, and TEST splits
 * minimizing a configurable global deficit loss function.
 * 
 * Algorithm:
 * 1. Longest Processing Time (LPT) Best-Fit Greedy Assignment.
 * 2. Candidate-Restricted Deterministic 2-Opt Local Refinement with bounded swap window and iteration caps.
 */

import { SplitRatios } from '../types/index.js';
import { deterministicShuffle } from '../prng/mulberry32.js';

export type AllocationObjective = 'normalized_squared_error' | 'absolute_percentage_error';

export interface GroupWeightEntry {
  groupKey: string;
  tokenWeight: number;
  docCount: number;
}

export interface SplitAllocationResult {
  groupAssignments: Map<string, 0 | 1 | 2>; // 0 = train, 1 = val, 2 = test
  targetRatios: { train: number; validation: number; test: number };
  achievedRatios: { train: number; validation: number; test: number };
  targetTokens: { train: number; validation: number; test: number };
  achievedTokens: { train: number; validation: number; test: number };
  achievedGroupCounts: { train: number; validation: number; test: number };
  achievedDocCounts: { train: number; validation: number; test: number };
  ratioDeltas: { train: number; validation: number; test: number };
  totalTokens: number;
  totalGroups: number;
  objectiveType: AllocationObjective;
  finalObjectiveLoss: number;
  refinementIterationsPerformed: number;
  swapsExecuted: number;
}

export interface AllocatorOptions {
  objective?: AllocationObjective;
  seed?: number;
  maxSwapCandidates?: number;
  maxRefinementIterations?: number;
}

export class WeightedGroupAllocator {
  private readonly objective: AllocationObjective;
  private readonly seed: number;
  private readonly maxSwapCandidates: number;
  private readonly maxRefinementIterations: number;

  constructor(options: AllocatorOptions = {}) {
    this.objective = options.objective || 'normalized_squared_error';
    this.seed = options.seed ?? 42;
    this.maxSwapCandidates = Math.max(10, options.maxSwapCandidates ?? 100);
    this.maxRefinementIterations = Math.max(0, options.maxRefinementIterations ?? 10);
  }

  /**
   * Computes the global allocation deficit loss for a given 3-split weight distribution.
   */
  public computeLoss(
    weights: [number, number, number],
    targets: [number, number, number],
    totalWeight: number,
    ratios: [number, number, number]
  ): number {
    if (totalWeight <= 0) return 0;

    if (this.objective === 'absolute_percentage_error') {
      let loss = 0;
      for (let s = 0; s < 3; s++) {
        const achievedRatio = weights[s] / totalWeight;
        loss += Math.abs(achievedRatio - ratios[s]);
      }
      return loss;
    }

    // Default: normalized squared relative error
    let loss = 0;
    for (let s = 0; s < 3; s++) {
      const target = Math.max(1, targets[s]);
      const diff = (weights[s] - target) / target;
      loss += diff * diff;
    }
    return loss;
  }

  /**
   * Allocates groups across Train (0), Validation (1), and Test (2).
   */
  public allocate(
    groups: GroupWeightEntry[],
    ratios: SplitRatios = { train: 0.95, validation: 0.03, test: 0.02 }
  ): SplitAllocationResult {
    const totalGroups = groups.length;
    let totalTokens = 0;
    let totalDocs = 0;

    for (let i = 0; i < totalGroups; i++) {
      totalTokens += groups[i].tokenWeight;
      totalDocs += groups[i].docCount;
    }

    const r: [number, number, number] = [ratios.train, ratios.validation, ratios.test];
    const targetTokens: [number, number, number] = [
      Math.round(totalTokens * r[0]),
      Math.round(totalTokens * r[1]),
      Math.round(totalTokens * r[2]),
    ];

    if (totalGroups === 0) {
      return this.emptyResult(ratios, targetTokens, totalTokens);
    }

    // Step 1: Deterministic LPT (Longest Processing Time First) Sorting with PRNG Tie-Breaker
    const sortedGroups = [...groups];
    // Deterministic pre-shuffle to randomize order of equal-sized groups
    deterministicShuffle(sortedGroups, this.seed);
    sortedGroups.sort((a, b) => b.tokenWeight - a.tokenWeight);

    // Split state tracking
    const assignments: (0 | 1 | 2)[] = new Array(totalGroups);
    const splitWeights: [number, number, number] = [0, 0, 0];
    const splitDocs: [number, number, number] = [0, 0, 0];
    const splitGroups: [number, number, number] = [0, 0, 0];

    // Step 2: Best-Fit Deficit Assignment (LPT Greedy)
    for (let i = 0; i < totalGroups; i++) {
      const w = sortedGroups[i].tokenWeight;
      let bestSplit: 0 | 1 | 2 = 0;
      let minLoss = Infinity;

      for (let s = 0; s < 3; s++) {
        const testWeights: [number, number, number] = [
          splitWeights[0] + (s === 0 ? w : 0),
          splitWeights[1] + (s === 1 ? w : 0),
          splitWeights[2] + (s === 2 ? w : 0),
        ];
        const prospectiveLoss = this.computeLoss(testWeights, targetTokens, totalTokens, r);
        if (prospectiveLoss < minLoss) {
          minLoss = prospectiveLoss;
          bestSplit = s as 0 | 1 | 2;
        }
      }

      assignments[i] = bestSplit;
      splitWeights[bestSplit] += w;
      splitDocs[bestSplit] += sortedGroups[i].docCount;
      splitGroups[bestSplit]++;
    }

    // Step 3: Candidate-Restricted Deterministic 2-Opt Local Refinement
    let currentLoss = this.computeLoss(splitWeights, targetTokens, totalTokens, r);
    let iterations = 0;
    let swapsExecuted = 0;

    if (this.maxRefinementIterations > 0 && totalGroups > 1) {
      // Form candidate pools bounded by maxSwapCandidates per split
      while (iterations < this.maxRefinementIterations) {
        iterations++;
        let improvedInThisPass = false;

        // Collect candidates for each split (take largest variance contributors)
        const candidatesBySplit: number[][] = [[], [], []];
        for (let i = 0; i < totalGroups; i++) {
          const s = assignments[i];
          if (candidatesBySplit[s].length < this.maxSwapCandidates) {
            candidatesBySplit[s].push(i);
          }
        }

        // Test pairwise swaps between splits (0-1, 0-2, 1-2)
        const splitPairs: [0 | 1 | 2, 0 | 1 | 2][] = [
          [0, 1],
          [0, 2],
          [1, 2],
        ];

        for (const [sA, sB] of splitPairs) {
          const poolA = candidatesBySplit[sA];
          const poolB = candidatesBySplit[sB];

          for (const idxA of poolA) {
            for (const idxB of poolB) {
              const wA = sortedGroups[idxA].tokenWeight;
              const wB = sortedGroups[idxB].tokenWeight;
              if (wA === wB) continue;

              const testWeights: [number, number, number] = [...splitWeights] as [number, number, number];
              testWeights[sA] = testWeights[sA] - wA + wB;
              testWeights[sB] = testWeights[sB] - wB + wA;

              const prospectiveLoss = this.computeLoss(testWeights, targetTokens, totalTokens, r);
              if (prospectiveLoss < currentLoss - 1e-9) {
                // Execute deterministic swap
                assignments[idxA] = sB;
                assignments[idxB] = sA;
                splitWeights[sA] = testWeights[sA];
                splitWeights[sB] = testWeights[sB];
                splitDocs[sA] += sortedGroups[idxB].docCount - sortedGroups[idxA].docCount;
                splitDocs[sB] += sortedGroups[idxA].docCount - sortedGroups[idxB].docCount;
                currentLoss = prospectiveLoss;
                swapsExecuted++;
                improvedInThisPass = true;
                break;
              }
            }
            if (improvedInThisPass) break;
          }
          if (improvedInThisPass) break;
        }

        if (!improvedInThisPass) {
          break; // Local minimum reached within candidate neighborhood
        }
      }
    }

    // Step 4: Assemble Map and Exact Metrics
    const groupAssignments = new Map<string, 0 | 1 | 2>();
    for (let i = 0; i < totalGroups; i++) {
      groupAssignments.set(sortedGroups[i].groupKey, assignments[i]);
    }

    const achievedTrainRatio = totalTokens > 0 ? splitWeights[0] / totalTokens : 0;
    const achievedValRatio = totalTokens > 0 ? splitWeights[1] / totalTokens : 0;
    const achievedTestRatio = totalTokens > 0 ? splitWeights[2] / totalTokens : 0;

    return {
      groupAssignments,
      targetRatios: { train: r[0], validation: r[1], test: r[2] },
      achievedRatios: {
        train: Number(achievedTrainRatio.toFixed(6)),
        validation: Number(achievedValRatio.toFixed(6)),
        test: Number(achievedTestRatio.toFixed(6)),
      },
      targetTokens: { train: targetTokens[0], validation: targetTokens[1], test: targetTokens[2] },
      achievedTokens: { train: splitWeights[0], validation: splitWeights[1], test: splitWeights[2] },
      achievedGroupCounts: { train: splitGroups[0], validation: splitGroups[1], test: splitGroups[2] },
      achievedDocCounts: { train: splitDocs[0], validation: splitDocs[1], test: splitDocs[2] },
      ratioDeltas: {
        train: Number((achievedTrainRatio - r[0]).toFixed(6)),
        validation: Number((achievedValRatio - r[1]).toFixed(6)),
        test: Number((achievedTestRatio - r[2]).toFixed(6)),
      },
      totalTokens,
      totalGroups,
      objectiveType: this.objective,
      finalObjectiveLoss: Number(currentLoss.toFixed(8)),
      refinementIterationsPerformed: iterations,
      swapsExecuted,
    };
  }

  private emptyResult(
    ratios: SplitRatios,
    targetTokens: [number, number, number],
    totalTokens: number
  ): SplitAllocationResult {
    return {
      groupAssignments: new Map(),
      targetRatios: { train: ratios.train, validation: ratios.validation, test: ratios.test },
      achievedRatios: { train: 0, validation: 0, test: 0 },
      targetTokens: { train: targetTokens[0], validation: targetTokens[1], test: targetTokens[2] },
      achievedTokens: { train: 0, validation: 0, test: 0 },
      achievedGroupCounts: { train: 0, validation: 0, test: 0 },
      achievedDocCounts: { train: 0, validation: 0, test: 0 },
      ratioDeltas: { train: -ratios.train, validation: -ratios.validation, test: -ratios.test },
      totalTokens,
      totalGroups: 0,
      objectiveType: this.objective,
      finalObjectiveLoss: 0,
      refinementIterationsPerformed: 0,
      swapsExecuted: 0,
    };
  }
}
