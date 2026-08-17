import { describe, it, expect } from 'vitest';
import { DedupConfigLoader } from '../../src/dedup/config/dedupConfigLoader.js';

describe('DedupConfigLoader Subsystem', () => {
  const loader = new DedupConfigLoader();

  it('should load default deduplication configuration values correctly', () => {
    const config = loader.load();
    expect(config.corpusInputPath).toBe('output/validated');
    expect(config.deduplicatedOutputPath).toBe('output/deduplicated/deduplicated.jsonl');
    expect(config.reportOutputPath).toBe('output/deduplicated/duplicates_removed.json');
    expect(config.simHashMaxHammingDistance).toBe(4);
    expect(config.minHashJaccardThreshold).toBe(0.85);
    expect(config.shingleSize).toBe(5);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      corpusInputPath: 'custom/corpus.jsonl',
      simHashMaxHammingDistance: 2,
      minHashJaccardThreshold: 0.85,
    });

    expect(config.corpusInputPath).toBe('custom/corpus.jsonl');
    expect(config.simHashMaxHammingDistance).toBe(2);
    expect(config.minHashJaccardThreshold).toBe(0.85);
  });
});
