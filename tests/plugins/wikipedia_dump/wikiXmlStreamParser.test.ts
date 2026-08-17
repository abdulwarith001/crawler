import { describe, it, expect } from 'vitest';
import { Readable } from 'node:stream';
import { WikiXmlStreamParser } from '../../../src/plugins/wikipedia_dump/stream/wikiXmlStreamParser.js';
import { RawWikiXmlPage } from '../../../src/plugins/wikipedia_dump/types/index.js';

describe('WikiXmlStreamParser', () => {
  const parser = new WikiXmlStreamParser();

  it('should incrementally extract <page> tags from an XML stream', async () => {
    const mockXml = `
      <mediawiki>
        <page>
          <title>Computer science</title>
          <ns>0</ns>
          <id>1001</id>
          <revision>
            <timestamp>2026-01-01T00:00:00Z</timestamp>
            <text>Computer science is the study of computation.</text>
          </revision>
        </page>
        <page>
          <title>Talk:Computer science</title>
          <ns>1</ns>
          <id>1002</id>
          <revision>
            <text>Discussion about computer science.</text>
          </revision>
        </page>
        <page>
          <title>Algorithm</title>
          <ns>0</ns>
          <id>1003</id>
          <revision>
            <text>An algorithm is a finite sequence of instructions.</text>
          </revision>
        </page>
      </mediawiki>
    `;

    const stream = Readable.from(Buffer.from(mockXml));
    const pages: RawWikiXmlPage[] = [];

    await parser.parseStream(stream, false, async (page) => {
      pages.push(page);
    });

    expect(pages).toHaveLength(3);
    expect(pages[0].title).toBe('Computer science');
    expect(pages[0].namespace).toBe(0);
    expect(pages[0].id).toBe('1001');
    expect(pages[0].wikitext).toContain('study of computation');
    expect(pages[1].namespace).toBe(1);
    expect(pages[2].title).toBe('Algorithm');
  });
});
