import { describe, it, expect } from 'vitest';
import {
  WikiConfigLoader,
  InvalidWikiConfigError,
} from '../../src/plugins/wikipedia/config/wikiConfigLoader.js';

describe('WikiConfigLoader Subsystem', () => {
  const loader = new WikiConfigLoader();

  it('should load default configuration when valid seeds are provided', () => {
    const config = loader.load({ seeds: ['Artificial intelligence'] });

    expect(config.seeds).toEqual(['Artificial intelligence']);
    expect(config.maxDepth).toBe(3);
    expect(config.maxPages).toBe(500);
    expect(config.concurrency).toBe(20);
    expect(config.outputDir).toBe('output/raw/wikipedia');
    expect(config.cacheDir).toBe('.cache/wikipedia');
  });

  it('should apply custom configuration overrides correctly', () => {
    const config = loader.load({
      seeds: ['Linux', 'Operating system'],
      maxDepth: 5,
      maxPages: 1000,
      concurrency: 15,
      fresh: true,
      outputDir: 'custom/wikipedia',
    });

    expect(config.seeds).toEqual(['Linux', 'Operating system']);
    expect(config.maxDepth).toBe(5);
    expect(config.maxPages).toBe(1000);
    expect(config.concurrency).toBe(15);
    expect(config.fresh).toBe(true);
    expect(config.outputDir).toBe('custom/wikipedia');
  });

  it('should throw InvalidWikiConfigError when seeds array is missing or empty', () => {
    expect(() => loader.load({ seeds: [] })).toThrow(InvalidWikiConfigError);
    // @ts-expect-error Testing invalid input
    expect(() => loader.load({})).toThrow(InvalidWikiConfigError);
  });

  it('should throw InvalidWikiConfigError when maxPages or maxDepth is negative', () => {
    expect(() =>
      loader.load({
        seeds: ['Linux'],
        maxPages: -10,
      })
    ).toThrow(InvalidWikiConfigError);
  });
});
