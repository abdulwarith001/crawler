import { describe, it, expect } from 'vitest';
import { RedditAdapter } from '../../src/corpus/adapters/redditAdapter.js';
import { RedditQualityRule } from '../../src/validator/rules/plugins/redditRules.js';
import { ValidationSeverity } from '../../src/validator/types/index.js';

describe('Reddit Corpus Adapter & Validator Rule', () => {
  it('RedditAdapter maps transformed record to CorpusDocument', () => {
    const adapter = new RedditAdapter();
    expect(adapter.supports({ source: 'reddit' })).toBe(true);

    const doc = adapter.transform({
      id: 'reddit-math-123',
      source: 'reddit',
      title: 'Euler Characteristic in Algebraic Topology',
      subreddit: 'math',
      text: '# Euler Characteristic\n\nThe Euler characteristic is a topological invariant.',
      metadata: {
        score: 45,
        numComments: 18,
        compositeQualityScore: 0.68,
      },
    });

    expect(doc.id).toBe('reddit-math-123');
    expect(doc.plugin).toBe('reddit');
    expect(doc.language).toBe('English');
    expect(doc.metadata.subreddit).toBe('math');
  });

  it('RedditQualityRule validates document quality score and length', () => {
    const rule = new RedditQualityRule();
    expect(rule.name).toBe('RedditQualityRule');
    expect(rule.severity).toBe(ValidationSeverity.ERROR);

    const validDoc = {
      source: 'reddit',
      text: 'This is a high quality discussion regarding neural network architectures and mathematical proofs of convergence.',
      metadata: { compositeQualityScore: 0.65 },
    };
    expect(rule.validate(validDoc, {} as any)).toBeNull();

    const shortDoc = {
      source: 'reddit',
      text: 'Too short',
      metadata: { compositeQualityScore: 0.65 },
    };
    expect(rule.validate(shortDoc, {} as any)).not.toBeNull();
  });
});
