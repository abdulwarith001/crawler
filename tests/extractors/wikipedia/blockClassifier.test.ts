import { describe, it, expect } from 'vitest';
import { BlockClassifier } from '../../../src/extractors/wikipedia/classification/blockClassifier.js';

describe('BlockClassifier Subsystem', () => {
  const classifier = new BlockClassifier();

  it('should classify lead summary, headings, paragraphs, and references correctly', () => {
    const html = `
      <p>TypeScript is a free and open-source high-level programming language.</p>
      <h2>History</h2>
      <p>TypeScript was first released in October 2012.</p>
      <div class="reflist"><ol><li id="cite_1">Reference 1</li></ol></div>
    `;

    const { summary, sections } = classifier.extractSectionsAndSummary(html);

    expect(summary.text).toContain('TypeScript is a free and open-source');
    expect(sections).toHaveLength(4);

    expect(sections[0].type).toBe('summary');
    expect(sections[1].type).toBe('heading');
    expect(sections[1].title).toBe('History');
    expect(sections[1].level).toBe(2);

    expect(sections[2].type).toBe('paragraph');
    expect(sections[2].text).toContain('TypeScript was first released');

    expect(sections[3].type).toBe('reference');
  });
});
