import { describe, it, expect } from 'vitest';
import { ExtractorConfigLoader } from '../../../src/extractors/documentation/config/extractorConfigLoader.js';

describe('ExtractorConfigLoader Subsystem', () => {
  const loader = new ExtractorConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/raw/documentation');
    expect(config.outputDir).toBe('output/extracted/documentation');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/docs_raw',
      outputDir: 'custom/docs_extracted',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/docs_raw');
    expect(config.outputDir).toBe('custom/docs_extracted');
    expect(config.overwrite).toBe(false);
  });
});
