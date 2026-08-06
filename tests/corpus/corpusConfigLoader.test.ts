import { describe, it, expect } from 'vitest';
import { CorpusConfigLoader } from '../../src/corpus/config/corpusConfigLoader.js';

describe('CorpusConfigLoader Subsystem', () => {
  const loader = new CorpusConfigLoader();

  it('should load default corpus builder configuration options correctly', () => {
    const config = loader.load();
    expect(config.validatedInputDir).toBe('output/validated');
    expect(config.outputCorpusPath).toBe('output/corpus/corpus.jsonl');
    expect(config.skipInvalidRecords).toBe(true);
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      validatedInputDir: 'custom/validated',
      outputCorpusPath: 'custom/corpus/training.jsonl',
      skipInvalidRecords: false,
    });

    expect(config.validatedInputDir).toBe('custom/validated');
    expect(config.outputCorpusPath).toBe('custom/corpus/training.jsonl');
    expect(config.skipInvalidRecords).toBe(false);
  });
});
