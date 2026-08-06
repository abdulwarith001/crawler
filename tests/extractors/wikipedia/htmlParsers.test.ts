import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { InfoboxExtractor } from '../../../src/extractors/wikipedia/html/infoboxExtractor.js';
import { ReferenceExtractor } from '../../../src/extractors/wikipedia/html/referenceExtractor.js';
import { CategoryExtractor } from '../../../src/extractors/wikipedia/html/categoryExtractor.js';

describe('Wikipedia HTML Parsers Subsystems', () => {
  it('should extract infobox metadata key-values correctly', () => {
    const html = `
      <table class="infobox">
        <caption class="infobox-title">TypeScript</caption>
        <tr><th>Paradigm</th><td>Multi-paradigm</td></tr>
        <tr><th>Developer</th><td>Microsoft</td></tr>
      </table>
    `;
    const $ = cheerio.load(html);
    const extractor = new InfoboxExtractor();
    const infobox = extractor.extractInfobox($);

    expect(infobox?.title).toBe('TypeScript');
    expect(infobox?.data.Paradigm).toBe('Multi-paradigm');
    expect(infobox?.data.Developer).toBe('Microsoft');
  });

  it('should extract footnote references and citations correctly', () => {
    const html = `
      <div class="reflist">
        <ol class="references">
          <li id="cite_note-1">
            <span class="reference-text">TypeScript Overview. <a class="external" href="https://typescriptlang.org">Link</a></span>
          </li>
        </ol>
      </div>
    `;
    const $ = cheerio.load(html);
    const extractor = new ReferenceExtractor();
    const refs = extractor.extractReferences($);

    expect(refs).toHaveLength(1);
    expect(refs[0].id).toBe('cite_note-1');
    expect(refs[0].num).toBe(1);
    expect(refs[0].url).toBe('https://typescriptlang.org');
  });

  it('should extract article categories correctly', () => {
    const html = `
      <div id="mw-normal-catlinks">
        <ul>
          <li><a href="/wiki/Category:Programming_languages">Programming languages</a></li>
          <li><a href="/wiki/Category:TypeScript">TypeScript</a></li>
        </ul>
      </div>
    `;
    const $ = cheerio.load(html);
    const extractor = new CategoryExtractor();
    const categories = extractor.extractCategories($);

    expect(categories).toEqual(['Programming languages', 'TypeScript']);
  });
});
