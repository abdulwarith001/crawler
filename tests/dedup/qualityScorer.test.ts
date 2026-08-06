import { describe, it, expect } from 'vitest';
import { QualityScorer } from '../../src/dedup/engine/qualityScorer.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('QualityScorer Subsystem (Source Agnostic)', () => {
  const scorer = new QualityScorer();

  it('should calculate higher score for longer document with higher vocabulary diversity and metadata density', () => {
    const poorDoc: CorpusDocument = {
      id: '1',
      source: 'unknown',
      plugin: 'unknown',
      text: 'Short snippet',
      metadata: {},
    };

    const richDoc: CorpusDocument = {
      id: '2',
      source: 'unknown',
      plugin: 'unknown',
      title: 'Full Guide',
      language: 'Markdown',
      text: 'Longer code snippet and detailed explanation with lots of diverse vocabulary words to train the language model effectively.',
      metadata: {
        url: 'https://example.com/guide',
        license: 'MIT',
        metricScore: 5000,
      },
    };

    const poorScore = scorer.scoreDocument(poorDoc);
    const richScore = scorer.scoreDocument(richDoc);

    expect(richScore).toBeGreaterThan(poorScore);
  });

  it('should select superior document when comparing two duplicates without knowing data source', () => {
    const docA: CorpusDocument = {
      id: 'a',
      source: 'src1',
      plugin: 'plugin1',
      title: 'API Document',
      text: 'API documentation page text',
      metadata: {},
    };

    const docB: CorpusDocument = {
      id: 'b',
      source: 'src2',
      plugin: 'plugin2',
      title: 'API Document Reference',
      language: 'Markdown',
      text: 'Detailed API documentation page with complete references, parameters, return types, and code examples.',
      metadata: {
        url: 'https://example.com/reference',
        category: 'reference',
      },
    };

    const best = scorer.selectBestDocument(docA, docB);
    expect(best.id).toBe('b');
  });
});
