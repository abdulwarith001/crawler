import { describe, it, expect } from 'vitest';
import * as cheerio from 'cheerio';
import { TableExtractor } from '../../../src/extractors/documentation/html/tableExtractor.js';

describe('TableExtractor Subsystem', () => {
  const extractor = new TableExtractor();

  it('should extract table headers and rows correctly', () => {
    const html = `
      <table>
        <thead>
          <tr>
            <th>Option</th>
            <th>Type</th>
            <th>Description</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>--fresh</td>
            <td>boolean</td>
            <td>Start clean</td>
          </tr>
          <tr>
            <td>--depth</td>
            <td>number</td>
            <td>Max crawl depth</td>
          </tr>
        </tbody>
      </table>
    `;

    const $ = cheerio.load(html);
    const tables = extractor.extractTables($);

    expect(tables).toHaveLength(1);
    expect(tables[0].headers).toEqual(['Option', 'Type', 'Description']);
    expect(tables[0].rows).toEqual([
      ['--fresh', 'boolean', 'Start clean'],
      ['--depth', 'number', 'Max crawl depth'],
    ]);
    expect(tables[0].html).toContain('<table>');
  });
});
