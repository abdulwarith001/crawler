import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import * as os from 'node:os';
import AdmZip from 'adm-zip';
import { GutenbergCleaner } from '../../src/extractors/books/cleaners/gutenbergCleaner.js';
import { TextParser } from '../../src/extractors/books/parsers/textParser.js';
import { MarkdownParser } from '../../src/extractors/books/parsers/markdownParser.js';
import { HtmlParser } from '../../src/extractors/books/parsers/htmlParser.js';
import { EpubParser } from '../../src/extractors/books/parsers/epubParser.js';
import { BookExtractor } from '../../src/extractors/books/bookExtractor.js';

describe('Books Extractor & Parsers', () => {
  let tempDir: string;

  beforeEach(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'books-extract-test-'));
  });

  afterEach(async () => {
    await fs.rm(tempDir, { recursive: true, force: true });
  });

  describe('IllustrationHandler', () => {
    it('should preserve meaningful illustration captions and only remove standalone empty placeholders', () => {
      const textWithCaptions = [
        'Chapter 1',
        '',
        '[Illustration]', // Standalone empty placeholder
        '',
        'Alice was beginning to get very tired of sitting by her sister on the bank.',
        '',
        '[Illustration: The White Rabbit checking his watch by John Tenniel]', // Meaningful caption
        '',
        'So she was considering in her own mind whether the pleasure of making a daisy-chain would be worth the trouble.',
      ].join('\n');

      const processed = TextParser.parse(textWithCaptions);

      expect(processed.fullText).not.toMatch(/^[ \t]*\[Illustration\][ \t]*$/m);
      expect(processed.fullText).toContain('[Illustration: The White Rabbit checking his watch by John Tenniel]');
      expect(processed.fullText).toContain('Alice was beginning to get very tired');
    });
  });

  describe('GutenbergCleaner', () => {
    it('should strip header and footer boilerplate while preserving book text and footnotes', () => {
      const rawText = [
        'The Project Gutenberg eBook of Frankenstein',
        '*** START OF THE PROJECT GUTENBERG EBOOK FRANKENSTEIN ***',
        'Title: Frankenstein',
        'Author: Mary Wollstonecraft Shelley',
        '',
        'Letter 1',
        'To Mrs. Saville, England.',
        'St. Petersburgh, Dec. 11th, 17--.',
        '',
        'Footnote 1: Historical note on St. Petersburgh expedition.',
        '',
        '*** END OF THE PROJECT GUTENBERG EBOOK FRANKENSTEIN ***',
        'Most people start at our Web site which has the main PG search facility.',
      ].join('\n');

      const cleaned = GutenbergCleaner.clean(rawText);

      expect(cleaned).not.toContain('START OF THE PROJECT GUTENBERG');
      expect(cleaned).not.toContain('END OF THE PROJECT GUTENBERG');
      expect(cleaned).not.toContain('Most people start at our Web site');
      expect(cleaned).toContain('Letter 1');
      expect(cleaned).toContain('Footnote 1: Historical note');
    });
  });

  describe('TextParser', () => {
    it('should extract title, author, and partition chapters while preserving 100% of body text', () => {
      const bookText = [
        'Title: Great Expectations',
        'Author: Charles Dickens',
        '',
        'Chapter 1',
        'My father’s family name being Pirrip, and my christian name Philip, my infant tongue could make of both names nothing longer or more explicit than Pip.',
        '',
        'Chapter 2',
        'My sister, Mrs. Joe Gargery, was more than twenty years older than I, and had established a great reputation with herself and the neighbours.',
      ].join('\n');

      const parsed = TextParser.parse(bookText);

      expect(parsed.title).toBe('Great Expectations');
      expect(parsed.author).toBe('Charles Dickens');
      expect(parsed.chapters.length).toBe(2);
      expect(parsed.chapters[0].title).toBe('Chapter 1');
      expect(parsed.chapters[1].title).toBe('Chapter 2');
      expect(parsed.fullText).toContain('# Great Expectations');
      expect(parsed.fullText).toContain('*By Charles Dickens*');
      expect(parsed.fullText).toContain('My father’s family name being Pirrip');
      expect(parsed.fullText).toContain('My sister, Mrs. Joe Gargery');
    });

    it('should preserve unsectioned books without inventing fake chapter titles or boundaries', () => {
      const shortStory = [
        'Title: The Tell-Tale Heart',
        'Author: Edgar Allan Poe',
        '',
        'True! -- nervous -- very, very dreadfully nervous I had been and am; but why will you say that I am mad?',
        'The disease had sharpened my senses -- not destroyed -- not dulled them.',
      ].join('\n');

      const parsed = TextParser.parse(shortStory);

      expect(parsed.title).toBe('The Tell-Tale Heart');
      expect(parsed.author).toBe('Edgar Allan Poe');
      expect(parsed.chapters.length).toBe(1);
      expect(parsed.chapters[0].title).toBeUndefined(); // Never invent "Chapter 1" or "Section 1"
      expect(parsed.fullText).not.toContain('## Chapter');
      expect(parsed.fullText).not.toContain('## Section');
      expect(parsed.fullText).toContain('True! -- nervous');
    });

    it('should preserve diverse book sections like Preface, Introduction, Epilogue, and Appendix', () => {
      const structuredBook = [
        'Title: Historical Treatise',
        'Author: Dr. Historian',
        '',
        'Preface',
        'This book explores ancient architecture.',
        '',
        'Introduction',
        'We begin with the dawn of civilization.',
        '',
        'Chapter 1: The First Monoliths',
        'Early builders used stone tools.',
        '',
        'Epilogue',
        'Looking forward into the modern era.',
        '',
        'Appendix: Archaeological Dating Tables',
        'Radiocarbon data table summary.',
      ].join('\n');

      const parsed = TextParser.parse(structuredBook);

      expect(parsed.chapters.length).toBe(5);
      expect(parsed.chapters[0].title).toBe('Preface');
      expect(parsed.chapters[1].title).toBe('Introduction');
      expect(parsed.chapters[2].title).toBe('Chapter 1: The First Monoliths');
      expect(parsed.chapters[3].title).toBe('Epilogue');
      expect(parsed.chapters[4].title).toBe('Appendix: Archaeological Dating Tables');
    });
  });

  describe('MarkdownParser', () => {
    it('should preserve headings, lists, and code blocks in markdown books', () => {
      const md = [
        '---',
        'title: "TypeScript Deep Dive"',
        'author: "Basarat Ali Syed"',
        '---',
        '',
        '# TypeScript Deep Dive',
        '',
        '## Chapter 1: JavaScript Basics',
        '',
        'JavaScript is an amazing language with dynamic types.',
        '',
        '```typescript',
        'const answer: number = 42;',
        '```',
        '',
        '- Point A',
        '- Point B',
      ].join('\n');

      const parsed = MarkdownParser.parse(md);

      expect(parsed.title).toBe('TypeScript Deep Dive');
      expect(parsed.author).toBe('Basarat Ali Syed');
      expect(parsed.fullText).toContain('```typescript');
      expect(parsed.fullText).toContain('- Point A');
    });
  });

  describe('HtmlParser', () => {
    it('should remove nav/script tags and extract clean structured text', () => {
      const html = `
        <!DOCTYPE html>
        <html>
          <head>
            <title>The Art of War</title>
            <meta name="author" content="Sun Tzu">
            <script>console.log("ad script");</script>
          </head>
          <body>
            <nav><a href="/home">Home</a></nav>
            <main>
              <h1>The Art of War</h1>
              <h2>Chapter I: Laying Plans</h2>
              <p>Sun Tzu said: The art of war is of vital importance to the State.</p>
              <blockquote>It is a matter of life and death, a road either to safety or to ruin.</blockquote>
            </main>
            <footer>Copyright Notice</footer>
          </body>
        </html>
      `;

      const parsed = HtmlParser.parse(html);

      expect(parsed.title).toBe('The Art of War');
      expect(parsed.author).toBe('Sun Tzu');
      expect(parsed.fullText).not.toContain('console.log');
      expect(parsed.fullText).not.toContain('Copyright Notice');
      expect(parsed.fullText).toContain('The art of war is of vital importance to the State.');
      expect(parsed.fullText).toContain('> It is a matter of life and death');
    });
  });

  describe('EpubParser', () => {
    it('should parse EPUB in strict spine reading order', () => {
      const zip = new AdmZip();

      // 1. container.xml
      zip.addFile(
        'META-INF/container.xml',
        Buffer.from(`<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>`)
      );

      // 2. content.opf
      zip.addFile(
        'OEBPS/content.opf',
        Buffer.from(`<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Test EPUB Book</dc:title>
    <dc:creator>Test Author</dc:creator>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="chap2" href="ch02.xhtml" media-type="application/xhtml+xml"/>
    <item id="chap1" href="ch01.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="chap1"/>
    <itemref idref="chap2"/>
  </spine>
</package>`)
      );

      // 3. Chapter files
      zip.addFile(
        'OEBPS/ch01.xhtml',
        Buffer.from(`<!DOCTYPE html><html><body><h1>Chapter One</h1><p>First paragraph in book.</p></body></html>`)
      );
      zip.addFile(
        'OEBPS/ch02.xhtml',
        Buffer.from(`<!DOCTYPE html><html><body><h1>Chapter Two</h1><p>Second paragraph in book.</p></body></html>`)
      );

      const buffer = zip.toBuffer();
      const parsed = EpubParser.parse(buffer);

      expect(parsed.title).toBe('Test EPUB Book');
      expect(parsed.author).toBe('Test Author');
      expect(parsed.chapters.length).toBe(2);
      expect(parsed.chapters[0].title).toBe('Chapter One');
      expect(parsed.chapters[1].title).toBe('Chapter Two');
      expect(parsed.fullText.indexOf('Chapter One')).toBeLessThan(parsed.fullText.indexOf('Chapter Two'));
    });
  });

  describe('BookExtractor End-to-End', () => {
    it('should extract raw book file and save validated JSON with contentSha256', async () => {
      const rawDir = path.join(tempDir, 'raw');
      const extractedDir = path.join(tempDir, 'extracted');
      await fs.mkdir(rawDir, { recursive: true });

      const sampleBook = '# Pride and Prejudice\n\nIt is a truth universally acknowledged.';
      await fs.writeFile(path.join(rawDir, 'book.md'), sampleBook, 'utf-8');

      const extractor = new BookExtractor(rawDir, extractedDir);
      const summary = await extractor.extractAll(() => {});

      expect(summary.successful).toBe(1);
      expect(summary.failed).toBe(0);

      const files = await fs.readdir(extractedDir);
      expect(files.length).toBe(1);

      const extractedContent = JSON.parse(await fs.readFile(path.join(extractedDir, files[0]), 'utf-8'));
      expect(extractedContent.type).toBe('book');
      expect(extractedContent.metadata.contentSha256).toBeDefined();
      expect(extractedContent.fullText).toContain('truth universally acknowledged');
    });
  });
});
