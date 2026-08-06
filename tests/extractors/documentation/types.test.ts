import { describe, it, expect } from 'vitest';
import {
  SectionTypeSchema,
  DocSectionSchema,
  ExtractedDocDatasetSchema,
} from '../../../src/extractors/documentation/types/index.js';

describe('Documentation Extractor Domain Types & Zod Schemas', () => {
  it('should validate SectionType enum values correctly', () => {
    expect(SectionTypeSchema.parse('heading')).toBe('heading');
    expect(SectionTypeSchema.parse('warning')).toBe('warning');
    expect(SectionTypeSchema.parse('api-reference')).toBe('api-reference');
    expect(() => SectionTypeSchema.parse('invalid')).toThrow();
  });

  it('should validate DocSection record with raw uncleaned HTML', () => {
    const sectionData = {
      id: 'section-1',
      type: 'callout' as const,
      title: 'Note',
      html: '<div class="note"><p>Important note text.</p></div>',
      text: 'Important note text.',
    };

    const parsed = DocSectionSchema.parse(sectionData);
    expect(parsed.id).toBe('section-1');
    expect(parsed.type).toBe('callout');
    expect(parsed.html).toBe('<div class="note"><p>Important note text.</p></div>');
  });

  it('should validate complete ExtractedDocDataset payload', () => {
    const datasetData = {
      page: {
        url: 'https://nextjs.org/docs',
        title: 'Getting Started',
        language: 'en',
        siteName: 'Next.js Documentation',
      },
      sections: [
        {
          id: 'heading-1',
          type: 'heading' as const,
          level: 1,
          title: 'Getting Started',
          html: '<h1>Getting Started</h1>',
          text: 'Getting Started',
        },
      ],
      codeBlocks: [
        {
          language: 'bash',
          code: 'npm run dev',
          html: '<pre><code>npm run dev</code></pre>',
        },
      ],
      tables: [
        {
          headers: ['Option', 'Description'],
          rows: [['--fresh', 'Start clean']],
          html: '<table>...</table>',
        },
      ],
      links: [
        {
          text: 'Learn More',
          href: 'https://nextjs.org/docs/learn',
          isInternal: true,
        },
      ],
      metadata: {
        extractedAt: '2026-08-06T12:00:00.000Z',
        totalSections: 1,
        totalCodeBlocks: 1,
        totalTables: 1,
        totalLinks: 1,
      },
    };

    const parsed = ExtractedDocDatasetSchema.parse(datasetData);
    expect(parsed.page.title).toBe('Getting Started');
    expect(parsed.sections[0].type).toBe('heading');
    expect(parsed.codeBlocks[0].language).toBe('bash');
  });
});
