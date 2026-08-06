import { describe, it, expect } from 'vitest';
import { ExtractorConfigLoader } from '../../../src/extractors/wikipedia/config/extractorConfigLoader.js';

describe('ExtractorConfigLoader Subsystem', () => {
  const loader = new ExtractorConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/raw/wikipedia');
    expect(config.outputDir).toBe('output/extracted/wikipedia');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/wiki_raw',
      outputDir: 'custom/wiki_extracted',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/wiki_raw');
    expect(config.outputDir).toBe('custom/wiki_extracted');
    expect(config.overwrite).toBe(false);
  });
});
