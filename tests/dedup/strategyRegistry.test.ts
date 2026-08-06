import { describe, it, expect } from 'vitest';
import { StrategyRegistry } from '../../src/dedup/strategies/strategyRegistry.js';
import { ExactHashStrategy } from '../../src/dedup/strategies/exactHashStrategy.js';
import { NormalizedHashStrategy } from '../../src/dedup/strategies/normalizedHashStrategy.js';
import { SimHashStrategy } from '../../src/dedup/strategies/simHashStrategy.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('StrategyRegistry Subsystem', () => {
  it('should register strategies and sort them by stage order', () => {
    const registry = new StrategyRegistry();
    const sim = new SimHashStrategy();
    const exact = new ExactHashStrategy();
    const norm = new NormalizedHashStrategy();

    // Register out of order
    registry.registerStrategy(sim);
    registry.registerStrategy(exact);
    registry.registerStrategy(norm);

    const names = registry.getRegisteredStrategies();
    expect(names[0]).toBe('ExactHashStrategy'); // Stage 1
    expect(names[1]).toBe('NormalizedHashStrategy'); // Stage 2
    expect(names[2]).toBe('SimHashStrategy'); // Stage 3
  });

  it('should evaluate document against strategy chain and return first duplicate match', () => {
    const registry = new StrategyRegistry();
    registry.registerStrategy(new ExactHashStrategy());
    registry.registerStrategy(new NormalizedHashStrategy());

    const doc1: CorpusDocument = {
      id: 'doc-1',
      source: 'github',
      plugin: 'github',
      text: 'const x = 100;',
      metadata: {},
    };

    const doc2Exact: CorpusDocument = {
      id: 'doc-2',
      source: 'github',
      plugin: 'github',
      text: 'const x = 100;',
      metadata: {},
    };

    const res1 = registry.checkAndIndex(doc1);
    expect(res1.isDuplicate).toBe(false);

    const res2 = registry.checkAndIndex(doc2Exact);
    expect(res2.isDuplicate).toBe(true);
    expect(res2.strategyName).toBe('ExactHashStrategy');
  });
});
