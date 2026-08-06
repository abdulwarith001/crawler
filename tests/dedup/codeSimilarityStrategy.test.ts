import { describe, it, expect } from 'vitest';
import { CodeSimilarityStrategy } from '../../src/dedup/strategies/codeSimilarityStrategy.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('CodeSimilarityStrategy Subsystem (Source Agnostic)', () => {
  const strategy = new CodeSimilarityStrategy();

  const docCodeFromStackOverflow: CorpusDocument = {
    id: 'so-answer-101',
    source: 'stackoverflow',
    plugin: 'stackoverflow',
    text: 'function calculateTotal(items, taxRate) {\n  let total = 0;\n  for (const item of items) {\n    total += item.price * 1.05;\n  }\n  return total;\n}',
    metadata: {},
  };

  const docCodeFromDocSite: CorpusDocument = {
    id: 'doc-example-202',
    source: 'documentation',
    plugin: 'documentation',
    text: 'function computeSum(products, vatRate) {\n  let amount = 0;\n  for (const product of products) {\n    amount += product.price * 1.05;\n  }\n  return amount;\n}',
    metadata: {},
  };

  it('should normalize code variables, strings, and numbers into structural placeholders', () => {
    const rawCode = 'const count = 42; const greeting = "hello";';
    const normalized = strategy.normalizeCodeStructure(rawCode);

    expect(normalized).toContain('__NUM__');
    expect(normalized).toContain('"__STR__"');
  });

  it('should detect cloned code functions across completely different sources without knowing data origin', () => {
    strategy.clear();

    const res1 = strategy.checkAndIndex(docCodeFromStackOverflow);
    expect(res1.isDuplicate).toBe(false);

    const res2 = strategy.checkAndIndex(docCodeFromDocSite);
    expect(res2.isDuplicate).toBe(true);
    expect(res2.strategyName).toBe('CodeSimilarityStrategy');
    expect(res2.duplicateOfId).toBe('so-answer-101');
  });
});
