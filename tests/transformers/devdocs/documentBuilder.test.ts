import { describe, it, expect } from 'vitest';
import { DevDocsDocumentBuilder } from '../../../src/transformers/devdocs/formatting/documentBuilder.js';
import { ExtractedDevDocsDataset } from '../../../src/extractors/devdocs/types/index.js';

describe('DevDocsDocumentBuilder', () => {
  const builder = new DevDocsDocumentBuilder();

  const mockDataset: ExtractedDevDocsDataset = {
    slug: 'react',
    name: 'React',
    type: 'react',
    version: '18.3.1',
    release: '18.3.1',
    attribution: 'Meta Open Source',
    totalArticles: 1,
    articles: [
      {
        slug: 'react',
        path: 'hooks/useState',
        title: 'useState',
        markdown: '# useState\n\nState hook reference.\n\n```tsx\nconst [val, setVal] = useState(0);\n```',
        headings: ['useState'],
        codeBlocks: [{ language: 'tsx', code: 'const [val, setVal] = useState(0);' }],
        tables: [],
        callouts: [],
        tokenEstimate: 50,
      },
    ],
  };

  it('should build clean transformed documents with line 1 comment header', () => {
    const docs = builder.buildDocuments(mockDataset);
    expect(docs).toHaveLength(1);

    const doc = docs[0];
    expect(doc.id).toBe('devdocs-react-hooks-usestate');
    expect(doc.source).toBe('devdocs');
    expect(doc.title).toBe('useState');
    expect(doc.technology).toBe('React');
    expect(doc.text.startsWith('// devdocs/react/hooks/useState.md')).toBe(true);
    expect(doc.text).toContain('# useState');
    expect(doc.text).toContain('const [val, setVal] = useState(0);');
    expect(doc.metadata.slug).toBe('react');
    expect(doc.metadata.path).toBe('hooks/useState');
    expect(doc.metadata.estimatedTokens).toBeGreaterThan(0);
  });

  it('should use python style hash comment for python slugs', () => {
    const pythonDataset: ExtractedDevDocsDataset = {
      slug: 'python~3.12',
      name: 'Python',
      totalArticles: 1,
      articles: [
        {
          slug: 'python~3.12',
          path: 'library/asyncio',
          title: 'asyncio',
          markdown: '# asyncio\n\nAsynchronous I/O.',
          headings: ['asyncio'],
          codeBlocks: [],
          tables: [],
          callouts: [],
          tokenEstimate: 20,
        },
      ],
    };

    const docs = builder.buildDocuments(pythonDataset);
    expect(docs).toHaveLength(1);
    expect(docs[0].text.startsWith('# devdocs/python~3.12/library/asyncio.md')).toBe(true);
  });
});
