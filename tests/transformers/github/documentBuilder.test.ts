import { describe, it, expect } from 'vitest';
import { Formatter } from '../../../src/transformers/github/formatting/formatter.js';
import { DocumentBuilder } from '../../../src/transformers/github/formatting/documentBuilder.js';

describe('DocumentBuilder & Formatter Subsystems', () => {
  it('should format file document with clean repo name, extension, and ordered metadata', () => {
    const formatter = new Formatter();
    const docText = formatter.formatFileDocument(
      'abdulwarith001/abdulwarith001/always-secure',
      'src/app/api/secret/[id]/route.ts',
      'TypeScript',
      'TypeScript',
      'MIT',
      'export async function GET() {}'
    );

    expect(docText).toContain('Repository: abdulwarith001/always-secure');
    expect(docText).not.toContain('abdulwarith001/abdulwarith001/always-secure');
    expect(docText).toContain('Path: src/app/api/secret/[id]/route.ts');
    expect(docText).toContain('Extension: .ts');
    expect(docText).toContain('Language: TypeScript');
    expect(docText).toContain('Primary Language: TypeScript');
    expect(docText).toContain('License: MIT');
    expect(docText).toContain('Code:\nexport async function GET() {}');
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
});
