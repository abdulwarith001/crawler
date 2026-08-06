import { describe, it, expect } from 'vitest';
import { ValidatorConfigLoader } from '../../src/validator/config/validatorConfigLoader.js';

describe('ValidatorConfigLoader Subsystem', () => {
  const loader = new ValidatorConfigLoader();

  it('should load default validator configuration values correctly', () => {
    const config = loader.load();
    expect(config.minDocumentLength).toBe(20);
    expect(config.maxDocumentLength).toBe(2_000_000);
    expect(config.allowedLanguages).toContain('typescript');
    expect(config.strictMode).toBe(false);
    expect(config.reportOutputPath).toBe('output/validated/validation-report.json');
  });

  it('should allow custom configuration overrides', () => {
    const config = loader.load({
      minDocumentLength: 50,
      strictMode: true,
      reportOutputPath: 'custom/report.json',
    });

    expect(config.minDocumentLength).toBe(50);
    expect(config.strictMode).toBe(true);
    expect(config.reportOutputPath).toBe('custom/report.json');
  });
});
