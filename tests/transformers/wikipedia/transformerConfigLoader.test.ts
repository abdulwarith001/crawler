import { describe, it, expect } from 'vitest';
import { TransformerConfigLoader } from '../../../src/transformers/wikipedia/config/transformerConfigLoader.js';

describe('TransformerConfigLoader Subsystem', () => {
  const loader = new TransformerConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/extracted/wikipedia');
    expect(config.outputDir).toBe('output/transformed/wikipedia');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/extracted/wiki',
      outputDir: 'custom/transformed/wiki',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/extracted/wiki');
    expect(config.outputDir).toBe('custom/transformed/wiki');
    expect(config.overwrite).toBe(false);
  });
});
