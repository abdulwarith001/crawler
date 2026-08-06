import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { SectionClassifier } from '../../../src/extractors/documentation/classification/sectionClassifier.js';

describe('SectionClassifier Subsystem', () => {
  const classifier = new SectionClassifier();

  it('should classify heading elements correctly', () => {
    const html = '<article><h2>Installation</h2></article>';
    const $ = cheerio.load(html);
    const sections = classifier.extractSections($);

    expect(sections).toHaveLength(1);
    expect(sections[0].type).toBe('heading');
    expect(sections[0].level).toBe(2);
    expect(sections[0].title).toBe('Installation');
  });

  it('should classify callout notes, warnings, and api-references correctly', () => {
    const html = `
      <main>
        <div class="callout-note"><strong>Note:</strong> Important detail.</div>
        <div class="alert-warning"><strong>Warning:</strong> High risk action.</div>
        <div class="api-signature"><code>GET /api/v1/users</code></div>
      </main>
    `;

    const $ = cheerio.load(html);
    const sections = classifier.extractSections($);

    expect(sections).toHaveLength(3);
    expect(sections[0].type).toBe('callout');
    expect(sections[1].type).toBe('warning');
    expect(sections[2].type).toBe('api-reference');
  });
});
