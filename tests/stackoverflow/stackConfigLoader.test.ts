import { describe, it, expect } from 'vitest';
import {
  StackConfigLoader,
  InvalidStackConfigError,
} from '../../src/plugins/stackoverflow/config/stackConfigLoader.js';

describe('StackConfigLoader Configuration Engine', () => {
  const loader = new StackConfigLoader();

  it('should load default configuration when valid tags are provided', () => {
    const config = loader.load({ tags: ['reactjs', 'typescript'] });

    expect(config.tags).toEqual(['reactjs', 'typescript']);
    expect(config.maxQuestions).toBe(1000);
    expect(config.pageSize).toBe(100);
    expect(config.minScore).toBe(0);
    expect(config.acceptedAnswersOnly).toBe(false);
    expect(config.outputDir).toBe('output/raw/stackoverflow');
    expect(config.cacheDir).toBe('.cache/stackoverflow');
    expect(config.requestDelayMs).toBe(250);
  });

  it('should apply custom configuration overrides correctly', () => {
    const config = loader.load({
      tags: ['python'],
      maxQuestions: 500,
      minScore: 10,
      acceptedAnswersOnly: true,
      stackExchangeKey: 'my_api_key_123',
      outputDir: 'custom/stackoverflow',
    });

    expect(config.tags).toEqual(['python']);
    expect(config.maxQuestions).toBe(500);
    expect(config.minScore).toBe(10);
    expect(config.acceptedAnswersOnly).toBe(true);
    expect(config.stackExchangeKey).toBe('my_api_key_123');
    expect(config.outputDir).toBe('custom/stackoverflow');
  });

  it('should throw InvalidStackConfigError when tags array is missing or empty', () => {
    expect(() => loader.load({ tags: [] })).toThrow(InvalidStackConfigError);
    // @ts-expect-error Testing invalid input
    expect(() => loader.load({})).toThrow(InvalidStackConfigError);
  });

  it('should throw InvalidStackConfigError when numerical bounds are invalid', () => {
    expect(() =>
      loader.load({
        tags: ['reactjs'],
        pageSize: 500, // max is 100
      })
    ).toThrow(InvalidStackConfigError);
  });
});
