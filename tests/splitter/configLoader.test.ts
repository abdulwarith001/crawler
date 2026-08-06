import { describe, expect, it } from 'vitest';
import { SplitterConfigLoader } from '../../src/splitter/config/splitterConfigLoader.js';

describe('SplitterConfigLoader Subsystem', () => {
  const loader = new SplitterConfigLoader();

  it('should load default configuration values', () => {
    const config = loader.load();

    expect(config.inputPath).toBe('output/corpus/corpus.jsonl');
    expect(config.outputDir).toBe('output/datasets');
    expect(config.trainRatio).toBe(0.9);
    expect(config.validationRatio).toBe(0.05);
    expect(config.testRatio).toBe(0.05);
    expect(config.seed).toBe(42);
    expect(config.shuffle).toBe(true);
  });

  it('should accept custom valid ratios summing to 1.0', () => {
    const config = loader.load({
      trainRatio: 0.8,
      validationRatio: 0.1,
      testRatio: 0.1,
      seed: 12345,
    });

    expect(config.trainRatio).toBe(0.8);
    expect(config.validationRatio).toBe(0.1);
    expect(config.testRatio).toBe(0.1);
    expect(config.seed).toBe(12345);
  });

  it('should throw an error if ratio sum does not equal 1.0', () => {
    expect(() =>
      loader.load({
        trainRatio: 0.7,
        validationRatio: 0.2,
        testRatio: 0.2, // sum = 1.1
      })
    ).toThrow(/Total sum must equal 1.0/);
  });
});
