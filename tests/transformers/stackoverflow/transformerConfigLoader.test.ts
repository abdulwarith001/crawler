import { describe, it, expect } from 'vitest';
import { TransformerConfigLoader } from '../../../src/transformers/stackoverflow/config/transformerConfigLoader.js';

describe('TransformerConfigLoader Subsystem', () => {
  const loader = new TransformerConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/extracted/stackoverflow');
    expect(config.outputDir).toBe('output/transformed/stackoverflow');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/extracted/stack',
      outputDir: 'custom/transformed/stack',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/extracted/stack');
    expect(config.outputDir).toBe('custom/transformed/stack');
    expect(config.overwrite).toBe(false);
  });
});
