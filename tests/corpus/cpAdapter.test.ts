import { describe, it, expect } from 'vitest';
import { CompetitiveProgrammingAdapter } from '../../src/corpus/adapters/cpAdapter.js';

describe('CompetitiveProgrammingAdapter', () => {
  const adapter = new CompetitiveProgrammingAdapter();

  it('should support cp, cses, cp-algorithms and project-euler records', () => {
    expect(adapter.supports({ source: 'cp' })).toBe(true);
    expect(adapter.supports({ source: 'cses' })).toBe(true);
    expect(adapter.supports({ source: 'cp-algorithms' })).toBe(true);
    expect(adapter.supports({ source: 'project-euler' })).toBe(true);
    expect(adapter.supports({ source: 'github' })).toBe(false);
  });

  it('should transform CP document to universal CorpusDocument schema', () => {
    const record = {
      id: 'cp-cses-1068',
      source: 'cp',
      title: 'Weird Algorithm',
      category: 'Introductory Problems',
      difficulty: 'introductory',
      url: 'https://cses.fi/problemset/task/1068',
      text: '// cp/cses/introductory/weird_algorithm.md\n# Problem: Weird Algorithm',
      metadata: {
        wordCount: 120,
        estimatedTokens: 180,
      },
    };

    const doc = adapter.transform(record);
    expect(doc.id).toBe('cp-cses-1068');
    expect(doc.source).toBe('cp');
    expect(doc.plugin).toBe('cp');
    expect(doc.title).toBe('Weird Algorithm');
    expect(doc.text).toContain('Weird Algorithm');
    expect(doc.metadata.category).toBe('Introductory Problems');
  });
});
