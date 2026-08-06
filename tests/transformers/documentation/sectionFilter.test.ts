import { describe, it, expect } from 'vitest';
import { SectionFilter } from '../../../src/transformers/documentation/filter/sectionFilter.js';

describe('SectionFilter Subsystem', () => {
  const filter = new SectionFilter();

  it('should include instructional headings, paragraphs, and code examples', () => {
    const headingSection = {
      type: 'heading',
      text: 'app.use([path,] callback [, callback...])',
    };

    const paragraphSection = {
      type: 'paragraph',
      text: 'Mounts the specified middleware function or functions at the specified path.',
    };

    const exampleSection = {
      type: 'example',
      code: 'app.use(express.json());',
      text: 'app.use(express.json());',
    };

    expect(filter.shouldIncludeSection(headingSection)).toBe(true);
    expect(filter.shouldIncludeSection(paragraphSection)).toBe(true);
    expect(filter.shouldIncludeSection(exampleSection)).toBe(true);
  });

  it('should exclude navigation, sidebars, footers, and edit links', () => {
    const navSection = {
      type: 'navigation',
      text: 'Docs > Express > API Reference',
    };

    const editSection = {
      type: 'paragraph',
      text: 'Edit this page on GitHub',
    };

    const footerSection = {
      type: 'footer',
      text: 'Copyright 2026 StrongLoop',
    };

    expect(filter.shouldIncludeSection(navSection)).toBe(false);
    expect(filter.shouldIncludeSection(editSection)).toBe(false);
    expect(filter.shouldIncludeSection(footerSection)).toBe(false);
  });
});
