import { describe, it, expect } from 'vitest';
import { TransformerConfigLoader } from '../../../src/transformers/github/config/transformerConfigLoader.js';

describe('TransformerConfigLoader Subsystem', () => {
  const loader = new TransformerConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/extracted/github');
    expect(config.outputDir).toBe('output/transformed/github');
    expect(config.maxFileSizeBytes).toBe(500_000);
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/extracted',
      outputDir: 'custom/transformed',
      maxFileSizeBytes: 100_000,
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/extracted');
    expect(config.outputDir).toBe('custom/transformed');
    expect(config.maxFileSizeBytes).toBe(100_000);
    expect(config.overwrite).toBe(false);
  });
});
