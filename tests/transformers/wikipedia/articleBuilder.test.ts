import { describe, it, expect } from 'vitest';
import { Formatter } from '../../../src/transformers/wikipedia/formatting/formatter.js';
import { ArticleBuilder } from '../../../src/transformers/wikipedia/formatting/articleBuilder.js';

describe('ArticleBuilder & Formatter Subsystems', () => {
  it('should format Title, Summary, Section headings, and Tables correctly', () => {
    const formatter = new Formatter();
    const title = formatter.formatTitle('Operating System');
    expect(title).toBe('Title: Operating System\nSource: Wikipedia');

    const table = formatter.formatTable(['OS', 'Kernel'], [['Linux', 'Monolithic']], 'Comparison');
    expect(table).toContain('Table: Comparison');
    expect(table).toContain('| Linux | Monolithic |');
  });

  it('should build complete TransformedWikiDoc payload from raw extracted Wikipedia dataset', () => {
    const builder = new ArticleBuilder();
    const rawData = {
      title: 'Operating System',
      url: 'https://en.wikipedia.org/wiki/Operating_system',
      summary: 'An operating system (OS) is system software that manages hardware.',
      sections: [
        {
          heading: 'History',
          content: 'Early computers did not have an operating system.',
        },
        {
          heading: 'References',
          content: '1. Smith, John (2020). Computer Systems.',
        },
      ],
      tables: [
        {
          title: 'Popular OS',
          headers: ['Name', 'Type'],
          rows: [['Linux', 'Open Source']],
        },
      ],
    };

    const doc = builder.buildDocument(rawData);

    expect(doc.id).toBe('wiki-operating_system');
    expect(doc.source).toBe('wikipedia');
    expect(doc.title).toBe('Operating System');
    expect(doc.metadata.totalSectionsIncluded).toBe(1); // "References" filtered out
    expect(doc.metadata.totalTablesIncluded).toBe(1);
    expect(doc.text).toContain('Title: Operating System');
    expect(doc.text).toContain('Summary:\nAn operating system');
    expect(doc.text).toContain('## History');
    expect(doc.text).not.toContain('References');
  });
});
