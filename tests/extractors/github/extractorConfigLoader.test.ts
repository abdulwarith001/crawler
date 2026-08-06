import { describe, it, expect } from 'vitest';
import { ExtractorConfigLoader } from '../../../src/extractors/github/config/extractorConfigLoader.js';

describe('ExtractorConfigLoader Subsystem', () => {
  const loader = new ExtractorConfigLoader();

  it('should load default extractor configuration', () => {
    const config = loader.load();
    expect(config.inputDir).toBe('output/raw/github');
    expect(config.outputDir).toBe('output/extracted/github');
    expect(config.overwrite).toBe(true);
  });

  it('should apply custom configuration overrides correctly', () => {
    const config = loader.load({
      inputDir: 'custom/github_raw',
      outputDir: 'custom/github_extracted',
      overwrite: false,
    });

    expect(config.inputDir).toBe('custom/github_raw');
    expect(config.outputDir).toBe('custom/github_extracted');
    expect(config.overwrite).toBe(false);
  });
});
