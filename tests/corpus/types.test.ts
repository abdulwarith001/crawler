import { describe, it, expect } from 'vitest';
import { CorpusDocumentSchema } from '../../src/corpus/types/index.js';

describe('Universal Corpus Schema & Types', () => {
  it('should validate a valid CorpusDocument object', () => {
    const validDoc = {
      id: 'doc-123',
      source: 'github',
      plugin: 'github',
      title: 'vitejs/vite - README.md',
      language: 'TypeScript',
      text: '# Vite\nNext generation frontend tooling',
      metadata: {
        repository: 'vitejs/vite',
        stars: 65000,
        license: 'MIT',
        customTag: 'experimental',
      },
    };

    const parsed = CorpusDocumentSchema.parse(validDoc);
    expect(parsed.id).toBe('doc-123');
    expect(parsed.plugin).toBe('github');
    expect(parsed.metadata.repository).toBe('vitejs/vite');
    expect((parsed.metadata as any).customTag).toBe('experimental');
  });

  it('should reject invalid CorpusDocument missing required fields', () => {
    const invalidDoc = {
      id: 'doc-456',
      // missing source, plugin, and text
    };

    expect(() => CorpusDocumentSchema.parse(invalidDoc)).toThrow();
  });
});
