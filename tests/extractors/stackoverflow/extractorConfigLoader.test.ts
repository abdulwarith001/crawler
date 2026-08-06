import { describe, it, expect } from 'vitest';
import { ExtractorConfigLoader } from '../../../src/extractors/stackoverflow/config/extractorConfigLoader.js';

describe('ExtractorConfigLoader Subsystem', () => {
  const loader = new ExtractorConfigLoader();

  it('should load default configuration values correctly', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/raw/stackoverflow');
    expect(config.outputDir).toBe('output/extracted/stackoverflow');
    expect(config.overwrite).toBe(true);
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      inputDir: 'custom/so_raw',
      outputDir: 'custom/so_extracted',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/so_raw');
    expect(config.outputDir).toBe('custom/so_extracted');
    expect(config.overwrite).toBe(false);
  });
});
