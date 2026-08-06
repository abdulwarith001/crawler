import { describe, it, expect } from 'vitest';
import { DocConfigLoader, InvalidDocConfigError } from '../../src/plugins/documentation/config/docConfigLoader.js';

describe('DocConfigLoader', () => {
  const loader = new DocConfigLoader();

  it('should load default configuration when seedUrl is provided', () => {
    const config = loader.load({ seedUrl: 'https://react.dev' });

    expect(config.seedUrl).toBe('https://react.dev');
    expect(config.maxDepth).toBe(5);
    expect(config.maxPages).toBe(500);
    expect(config.concurrency).toBe(10);
    expect(config.outputDir).toBe('output/raw/documentation');
    expect(config.ignoredExtensions).toContain('pdf');
    expect(config.ignoredPaths).toContain('/search');
  });

  it('should apply custom configuration overrides correctly', () => {
    const config = loader.load({
      seedUrl: 'https://nextjs.org/docs',
      maxDepth: 3,
      maxPages: 100,
      scopedPathOnly: true,
    });

    expect(config.seedUrl).toBe('https://nextjs.org/docs');
    expect(config.maxDepth).toBe(3);
    expect(config.maxPages).toBe(100);
    expect(config.scopedPathOnly).toBe(true);
  });

  it('should throw InvalidDocConfigError for invalid or missing seedUrl', () => {
    expect(() => loader.load({ seedUrl: 'not-a-url' })).toThrow(InvalidDocConfigError);
  });

  it('should throw InvalidDocConfigError for invalid numerical bounds', () => {
    expect(() => loader.load({ seedUrl: 'https://react.dev', maxPages: 0 })).toThrow(InvalidDocConfigError);
    expect(() => loader.load({ seedUrl: 'https://react.dev', maxDepth: -1 })).toThrow(InvalidDocConfigError);
  });
});
