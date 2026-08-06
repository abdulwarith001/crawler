import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { CollectorConfigLoader, InvalidCollectorConfigError } from '../../src/plugins/github/config/configLoader.js';

describe('CollectorConfigLoader', () => {
  const loader = new CollectorConfigLoader();
  const originalEnvToken = process.env.GITHUB_TOKEN;

  beforeEach(() => {
    delete process.env.GITHUB_TOKEN;
  });

  afterEach(() => {
    if (originalEnvToken !== undefined) {
      process.env.GITHUB_TOKEN = originalEnvToken;
    } else {
      delete process.env.GITHUB_TOKEN;
    }
  });

  it('should load default configuration when no overrides are provided', () => {
    const config = loader.load();

    expect(config.maxFileSizeBytes).toBe(2 * 1024 * 1024);
    expect(config.concurrency).toBe(5);
    expect(config.retryCount).toBe(3);
    expect(config.ignoredDirectories).toContain('node_modules');
    expect(config.ignoredExtensions).toContain('zip');
    expect(config.outputDir).toBe('output/raw/github');
    expect(config.allowedLanguages).toContain('TypeScript');
  });

  it('should resolve GITHUB_TOKEN from process.env', () => {
    process.env.GITHUB_TOKEN = 'env_secret_token_123';
    const config = loader.load();

    expect(config.githubToken).toBe('env_secret_token_123');
  });

  it('should prioritize explicit githubToken over environment variable', () => {
    process.env.GITHUB_TOKEN = 'env_token';
    const config = loader.load({ githubToken: 'explicit_token' });

    expect(config.githubToken).toBe('explicit_token');
    expect(config.outputDir).toBe('output/raw/github');
  });

  it('should correctly apply custom configuration overrides', () => {
    const config = loader.load({
      concurrency: 10,
      maxFileSizeBytes: 5 * 1024 * 1024,
      ignoredDirectories: ['custom_dir'],
    });

    expect(config.concurrency).toBe(10);
    expect(config.maxFileSizeBytes).toBe(5 * 1024 * 1024);
    expect(config.ignoredDirectories).toEqual(['custom_dir']);
  });

  it('should throw InvalidCollectorConfigError on invalid parameters', () => {
    expect(() => loader.load({ concurrency: -1 })).toThrow(InvalidCollectorConfigError);
    expect(() => loader.load({ maxFileSizeBytes: 0 })).toThrow(InvalidCollectorConfigError);
  });
});
