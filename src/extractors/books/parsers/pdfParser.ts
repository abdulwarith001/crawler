import '../../../utils/polyfill.js';
import { createRequire } from 'node:module';
import type { BookChapter } from '../../../plugins/books/types/index.js';
import type { ParsedBookContent } from './textParser.js';

const require = createRequire(import.meta.url);
const pdfParseModule = require('pdf-parse');

export class PdfParser {
  static async parse(buffer: Buffer, fallbackTitle?: string): Promise<ParsedBookContent> {
    if (!buffer || buffer.length < 4 || buffer.subarray(0, 4).toString() !== '%PDF') {
      throw new Error('Invalid PDF structure: Missing %PDF file signature (file may be an HTML error/login page or corrupted download)');
    }

    let rawText = '';
    let title: string | undefined = fallbackTitle;
    let author: string | undefined = undefined;

    if (typeof pdfParseModule === 'function') {
      const data = await pdfParseModule(buffer);
      rawText = data.text || '';
      title = data.info?.Title?.trim() || fallbackTitle;
      author = data.info?.Author?.trim() || undefined;
    } else if (pdfParseModule?.PDFParse) {
      const instance = new pdfParseModule.PDFParse({ data: buffer });
      const textResult = await instance.getText();
      rawText = typeof textResult === 'string' ? textResult : textResult.text || '';

      try {
        const infoData = await instance.getInfo();
        title = infoData?.info?.Title?.trim() || fallbackTitle;
        author = infoData?.info?.Author?.trim() || undefined;
      } catch {}
    } else {
      throw new Error('Unsupported pdf-parse module format');
    }

    // Split PDF into discrete pages
    const sections = this.splitIntoPages(rawText);

    // Build unified continuous full text preserving 100% of the book text
    const fullBlocks: string[] = [];
    if (title) fullBlocks.push(`# ${title}`);
    if (author) fullBlocks.push(`*By ${author}*`);

    for (const sec of sections) {
      if (sec.content && sec.content.trim().length > 0) {
        fullBlocks.push(sec.content);
      }
    }

    return {
      title,
      author,
      chapters: sections,
      fullText: fullBlocks.join('\n\n').trim(),
    };
  }

  private static splitIntoPages(rawText: string): BookChapter[] {
    const rawPages = rawText.split(/(?=\n\s*--\s*\d+\s+of\s+\d+\s*--\s*\n|\f)/);
    const pages: BookChapter[] = [];

    let pageNumber = 1;
    for (const rawPage of rawPages) {
      const cleanContent = this.cleanPdfArtifacts(rawPage);
      if (cleanContent.length === 0) continue;

      pages.push({
        title: `Page ${pageNumber}`,
        content: cleanContent,
      });
      pageNumber++;
    }

    return pages.length > 0 ? pages : [{ title: 'Page 1', content: this.cleanPdfArtifacts(rawText) }];
  }

  private static cleanPdfArtifacts(text: string): string {
    return text
      .replace(/\r\n/g, '\n')
      // Remove PDF page indicators (e.g. "-- 1 of 647 --")
      .replace(/\n?\s*--\s*\d+\s+of\s+\d+\s*--\s*\n?/gi, '\n')
      // Remove repeated form feeds
      .replace(/\f/g, '\n\n')
      // Normalize excessive blank lines
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }
}
