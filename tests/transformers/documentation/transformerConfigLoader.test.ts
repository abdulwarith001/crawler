import { describe, it, expect } from 'vitest';
import { TransformerConfigLoader } from '../../../src/transformers/documentation/config/transformerConfigLoader.js';

describe('TransformerConfigLoader Subsystem', () => {
  const loader = new TransformerConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/extracted/documentation');
    expect(config.outputDir).toBe('output/transformed/documentation');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/extracted/doc',
      outputDir: 'custom/transformed/doc',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/extracted/doc');
    expect(config.outputDir).toBe('custom/transformed/doc');
    expect(config.overwrite).toBe(false);
  });
});
