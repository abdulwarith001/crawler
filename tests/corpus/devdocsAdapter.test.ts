import { describe, it, expect } from 'vitest';
import { DevDocsAdapter } from '../../src/corpus/adapters/devdocsAdapter.js';

describe('DevDocsAdapter', () => {
  const adapter = new DevDocsAdapter();

  it('should support records with source: devdocs', () => {
    expect(adapter.supports({ source: 'devdocs' })).toBe(true);
    expect(adapter.supports({ plugin: 'devdocs' })).toBe(true);
    expect(adapter.supports({ source: 'github' })).toBe(false);
  });

  it('should transform devdocs record into unified CorpusDocument', () => {
    const record = {
      id: 'devdocs-react-hooks-usestate',
      source: 'devdocs',
      title: 'useState',
      technology: 'React',
      version: '18.3.1',
      text: '// devdocs/react/hooks/useState.md\n# useState',
      metadata: {
        slug: 'react',
        path: 'hooks/useState',
        name: 'React',
        release: '18.3.1',
        estimatedTokens: 100,
      },
    };

    const corpusDoc = adapter.transform(record);
    expect(corpusDoc.id).toBe('devdocs-react-hooks-usestate');
    expect(corpusDoc.source).toBe('devdocs');
    expect(corpusDoc.plugin).toBe('devdocs');
    expect(corpusDoc.title).toBe('useState');
    expect(corpusDoc.language).toBe('English');
    expect(corpusDoc.text).toBe('// devdocs/react/hooks/useState.md\n# useState');
    expect(corpusDoc.metadata.technology).toBe('React');
    expect(corpusDoc.metadata.slug).toBe('react');
    expect(corpusDoc.metadata.estimatedTokens).toBe(100);
  });
});
