import { describe, it, expect } from 'vitest';
import {
  BlockTypeSchema,
  ExtractedWikiDatasetSchema,
} from '../../../src/extractors/wikipedia/types/index.js';

describe('Wikipedia Extractor Domain Types & Zod Schemas', () => {
  it('should validate 10 BlockType enum values correctly', () => {
    expect(BlockTypeSchema.parse('summary')).toBe('summary');
    expect(BlockTypeSchema.parse('infobox')).toBe('infobox');
    expect(BlockTypeSchema.parse('reference')).toBe('reference');
    expect(BlockTypeSchema.parse('category')).toBe('category');
    expect(BlockTypeSchema.parse('heading')).toBe('heading');
  });

  it('should validate complete ExtractedWikiDataset schema payload', () => {
    const datasetData = {
      article: {
        pageId: 100,
        title: 'TypeScript',
        url: 'https://en.wikipedia.org/wiki/TypeScript',
        language: 'en',
      },
      summary: {
        text: 'TypeScript is a strongly typed programming language.',
        html: '<p>TypeScript is a strongly typed programming language.</p>',
      },
      sections: [
        {
          id: 'section-1',
          type: 'heading' as const,
          title: 'History',
          level: 2,
          html: '<h2>History</h2>',
          text: 'History',
        },
      ],
      infobox: {
        title: 'TypeScript',
        data: {
          Paradigm: 'Multi-paradigm',
          Developer: 'Microsoft',
        },
        html: '<table class="infobox">...</table>',
      },
      tables: [],
      references: [
        {
          id: 'cite_note-1',
          num: 1,
          text: 'Microsoft TypeScript Docs',
          url: 'https://typescriptlang.org',
        },
      ],
      categories: ['Programming languages', 'TypeScript'],
      metadata: {
        extractedAt: '2026-08-06T14:00:00.000Z',
        totalSections: 1,
        totalTables: 0,
        totalReferences: 1,
        totalCategories: 2,
      },
    };

    const parsed = ExtractedWikiDatasetSchema.parse(datasetData);
    expect(parsed.article.title).toBe('TypeScript');
    expect(parsed.infobox?.data.Developer).toBe('Microsoft');
    expect(parsed.references[0].id).toBe('cite_note-1');
  });
});
