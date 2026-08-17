import { describe, it, expect } from 'vitest';
import { Formatter } from '../../../src/transformers/github/formatting/formatter.js';
import { DocumentBuilder } from '../../../src/transformers/github/formatting/documentBuilder.js';

describe('DocumentBuilder & Formatter Subsystems', () => {
  it('should format file document with lightweight language-aware filepath comment header', () => {
    const formatter = new Formatter();
    
    // TypeScript / JS
    const tsDoc = formatter.formatFileDocument(
      'abdulwarith001/abdulwarith001/always-secure',
      'src/app/api/secret/[id]/route.ts',
      'TypeScript',
      'TypeScript',
      'MIT',
      'export async function GET() {}'
    );
    expect(tsDoc).toBe('// abdulwarith001/always-secure/src/app/api/secret/[id]/route.ts\nexport async function GET() {}');

    // Python
    const pyDoc = formatter.formatFileDocument(
      'pallets/flask',
      'src/flask/app.py',
      'Python',
      'Python',
      'BSD-3-Clause',
      'class Flask(App): pass'
    );
    expect(pyDoc).toBe('# pallets/flask/src/flask/app.py\nclass Flask(App): pass');
  });

  it('should build complete TransformedDocument payload from raw extracted dataset', () => {
    const builder = new DocumentBuilder();
    const rawData = {
      repository: 'abdulwarith001/nova',
      description: 'AI Engine',
      language: 'TypeScript',
      license: 'MIT',
      readme: '# Nova Engine\nAI pipeline.',
      files: [
        {
          path: 'src/main.ts',
          category: 'source',
          language: 'TypeScript',
          code: 'export function main() {}',
        },
        {
          path: 'assets/logo.png',
          category: 'binary',
          code: 'BINARY',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);

    expect(doc.id).toBe('github-abdulwarith001-nova');
    expect(doc.source).toBe('github');
    expect(doc.repository).toBe('abdulwarith001/nova');
    expect(doc.metadata.totalFilesIncluded).toBe(1);
    expect(doc.text).toContain('abdulwarith001/nova');
    expect(doc.text).toContain('# Nova Engine');
    expect(doc.text).toContain('src/main.ts');
    expect(doc.text).not.toContain('assets/logo.png');
  });

  it('should build per-file documents with lightweight filepath comment and complete metadata', () => {
    const builder = new DocumentBuilder();
    const rawData = {
      repository: 'facebook/react',
      description: 'The library for web and native user interfaces',
      language: 'JavaScript',
      license: 'MIT',
      files: [
        {
          path: 'packages/react/src/React.js',
          category: 'source',
          language: 'JavaScript',
          code: 'import { isValidElement } from "./ReactElement";\nexport default React;',
        },
      ],
    };

    const docs = builder.buildDocuments(rawData);
    expect(docs.length).toBe(1);
    expect(docs[0].text).toContain('// facebook/react/packages/react/src/React.js');
    expect(docs[0].text).toContain('import { isValidElement } from "./ReactElement";');
    expect(docs[0].metadata.repository).toBe('facebook/react');
    expect(docs[0].metadata.path).toBe('packages/react/src/React.js');
    expect(docs[0].metadata.extension).toBe('.js');
    expect(docs[0].metadata.license).toBe('MIT');
  });
});
