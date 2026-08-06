import { describe, it, expect } from 'vitest';
import { GitHubAdapter } from '../../src/corpus/adapters/githubAdapter.js';
import { DocsAdapter } from '../../src/corpus/adapters/docsAdapter.js';
import { StackOverflowAdapter } from '../../src/corpus/adapters/stackoverflowAdapter.js';
import { WikipediaAdapter } from '../../src/corpus/adapters/wikipediaAdapter.js';

describe('Plugin-Specific Adapters Subsystem', () => {
  it('GitHubAdapter should normalize GitHub records and preserve repository metadata', () => {
    const adapter = new GitHubAdapter();
    const ghRecord = {
      id: 'github-vite',
      source: 'github',
      title: 'vitejs/vite - README.md',
      repository: 'vitejs/vite',
      language: 'TypeScript',
      license: 'MIT',
      text: '# Vite',
      metadata: { stars: 65000 },
    };

    expect(adapter.supports(ghRecord)).toBe(true);
    const doc = adapter.transform(ghRecord);
    expect(doc.id).toBe('github-vite');
    expect(doc.plugin).toBe('github');
    expect(doc.title).toBe('vitejs/vite - README.md');
    expect(doc.metadata.repository).toBe('vitejs/vite');
    expect(doc.metadata.license).toBe('MIT');
  });

  it('DocsAdapter should normalize documentation pages and preserve URL category', () => {
    const adapter = new DocsAdapter();
    const docRecord = {
      id: 'doc-react',
      source: 'documentation',
      title: 'useState Hook',
      url: 'https://react.dev/reference/react/useState',
      text: 'useState is a React Hook',
      category: 'reference',
    };

    expect(adapter.supports(docRecord)).toBe(true);
    const doc = adapter.transform(docRecord);
    expect(doc.plugin).toBe('documentation');
    expect(doc.metadata.url).toBe('https://react.dev/reference/react/useState');
  });

  it('StackOverflowAdapter should normalize Q&A threads and preserve tags and author', () => {
    const adapter = new StackOverflowAdapter();
    const stackRecord = {
      id: 'stack-123',
      source: 'stackoverflow',
      title: 'How to use React Hooks?',
      url: 'https://stackoverflow.com/q/123',
      author: 'JohnDoe',
      tags: ['reactjs', 'javascript'],
      text: 'Question & Answers content',
    };

    expect(adapter.supports(stackRecord)).toBe(true);
    const doc = adapter.transform(stackRecord);
    expect(doc.plugin).toBe('stackoverflow');
    expect(doc.metadata.author).toBe('JohnDoe');
    expect(doc.metadata.tags).toContain('reactjs');
  });

  it('WikipediaAdapter should normalize Wikipedia articles and preserve article URL', () => {
    const adapter = new WikipediaAdapter();
    const wikiRecord = {
      id: 'wiki-ai',
      source: 'wikipedia',
      title: 'Artificial Intelligence',
      url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
      text: 'AI is intelligence demonstrated by machines',
    };

    expect(adapter.supports(wikiRecord)).toBe(true);
    const doc = adapter.transform(wikiRecord);
    expect(doc.plugin).toBe('wikipedia');
    expect(doc.title).toBe('Artificial Intelligence');
    expect(doc.metadata.url).toBe('https://en.wikipedia.org/wiki/Artificial_intelligence');
  });
});
