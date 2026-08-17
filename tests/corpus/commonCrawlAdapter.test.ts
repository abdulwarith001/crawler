import { describe, it, expect } from 'vitest';
import { CommonCrawlAdapter } from '../../src/corpus/adapters/commonCrawlAdapter.js';
import { CommonCrawlQualityRule } from '../../src/validator/rules/plugins/commonCrawlRules.js';
import { ValidationSeverity } from '../../src/validator/types/index.js';

describe('CommonCrawlAdapter & CommonCrawlQualityRule', () => {
  it('CommonCrawlAdapter transforms retained record into CorpusDocument', () => {
    const adapter = new CommonCrawlAdapter();
    expect(adapter.supports({ source: 'commoncrawl' })).toBe(true);

    const doc = adapter.transform({
      id: 'cc-2024-51-12345',
      source: 'commoncrawl',
      title: 'Differential Geometry Lecture Notes',
      url: 'https://mit.edu/math/diffgeom.html',
      text: 'Differential geometry is a mathematical discipline that uses the techniques of differential calculus, integral calculus, linear algebra and multilinear algebra to study problems in geometry.',
      textHash: 'abc1234567890def',
      qualityScore: 0.82,
      crawlId: 'CC-MAIN-2024-51',
      metadata: {
        charCount: 200,
        wordCount: 30,
        estimatedTokens: 50,
      },
    });

    expect(doc.id).toBe('cc-2024-51-12345');
    expect(doc.plugin).toBe('commoncrawl');
    expect(doc.metadata.textHash).toBe('abc1234567890def');
    expect(doc.metadata.qualityScore).toBe(0.82);
  });

  it('CommonCrawlQualityRule validates document length and quality score', () => {
    const rule = new CommonCrawlQualityRule();
    expect(rule.name).toBe('CommonCrawlQualityRule');
    expect(rule.severity).toBe(ValidationSeverity.ERROR);

    const validDoc = {
      source: 'commoncrawl',
      text: 'A'.repeat(300),
      qualityScore: 0.65,
    };
    expect(rule.validate(validDoc, {} as any)).toBeNull();

    const shortDoc = {
      source: 'commoncrawl',
      text: 'Short',
      qualityScore: 0.65,
    };
    expect(rule.validate(shortDoc, {} as any)).not.toBeNull();
  });
});
