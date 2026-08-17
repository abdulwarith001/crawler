import { describe, it, expect, vi } from 'vitest';
import { RedditConfigSchema } from '../../../src/plugins/reddit/types/index.js';
import { RedditArchiveClient } from '../../../src/plugins/reddit/client/redditArchiveClient.js';

describe('Reddit Plugin - Client & Config', () => {
  it('validates default Reddit configuration', () => {
    const valid = RedditConfigSchema.parse({
      subreddits: ['MachineLearning', 'programming'],
    });

    expect(valid.subreddits).toEqual(['MachineLearning', 'programming']);
    expect(valid.qualityThresholds.minCompositeQualityScore).toBe(0.50);
    expect(valid.minBodyLengthChars).toBe(60);
  });

  it('instantiates RedditArchiveClient successfully', () => {
    const config = RedditConfigSchema.parse({
      subreddits: ['AskScience'],
      maxItemsPerSubreddit: 10,
    });
    const client = new RedditArchiveClient(config);
    expect(client).toBeDefined();
  });
});
