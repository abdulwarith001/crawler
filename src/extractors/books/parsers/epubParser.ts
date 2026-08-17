import { createRequire } from 'node:module';
import * as cheerio from 'cheerio';
import * as path from 'node:path';
import type { BookChapter } from '../../../plugins/books/types/index.js';
import { IllustrationHandler } from '../cleaners/illustrationHandler.js';
import type { ParsedBookContent } from './textParser.js';

const require = createRequire(import.meta.url);
const AdmZip = require('adm-zip');

export class EpubParser {
  static parse(buffer: Buffer, fallbackTitle?: string): ParsedBookContent {
    const zip = new AdmZip(buffer);
    const zipEntries = zip.getEntries();

    // 1. Locate container.xml to find the root OPF file path
    const containerEntry = zip.getEntry('META-INF/container.xml');
    if (!containerEntry) {
      throw new Error('Invalid EPUB: META-INF/container.xml not found.');
    }

    const containerXml = containerEntry.getData().toString('utf-8');
    const $container = cheerio.load(containerXml, { xmlMode: true });
    const opfPath = $container('rootfile').attr('full-path');

    if (!opfPath) {
      throw new Error('Invalid EPUB: Root OPF file not defined in container.xml');
    }

    // 2. Read and parse the OPF package document
    const opfEntry = zip.getEntry(opfPath);
    if (!opfEntry) {
      throw new Error(`Invalid EPUB: OPF package file not found at "${opfPath}"`);
    }

    const opfDir = path.dirname(opfPath);
    const opfXml = opfEntry.getData().toString('utf-8');
    const $opf = cheerio.load(opfXml, { xmlMode: true });

    // Metadata extraction
    const title = $opf('dc\\:title, title').first().text().trim() || fallbackTitle;
    const author = $opf('dc\\:creator, creator').first().text().trim() || undefined;
    const language = $opf('dc\\:language, language').first().text().trim() || undefined;

    // Build Manifest Map: id -> relative file path
    const manifest = new Map<string, string>();
    $opf('manifest > item').each((_, item) => {
      const id = $opf(item).attr('id');
      const href = $opf(item).attr('href');
      if (id && href) {
        // Resolve path relative to OPF directory
        const resolvedHref = opfDir && opfDir !== '.' ? path.join(opfDir, href).replace(/\\/g, '/') : href;
        manifest.set(id, resolvedHref);
      }
    });

    // 3. Extract items in true reading order from Spine
    const orderedFiles: string[] = [];
    $opf('spine > itemref').each((_, itemref) => {
      const idref = $opf(itemref).attr('idref');
      if (idref && manifest.has(idref)) {
        orderedFiles.push(manifest.get(idref)!);
      }
    });

    // 4. Parse each document in spine reading order preserving true structure
    const sections: BookChapter[] = [];

    for (const filePath of orderedFiles) {
      const decodedPath = decodeURIComponent(filePath);
      let entry = zip.getEntry(filePath) || zip.getEntry(decodedPath);

      if (!entry) {
        entry = zipEntries.find(
          (e: { entryName: string }) =>
            e.entryName === filePath || e.entryName === decodedPath || e.entryName.endsWith(path.basename(filePath))
        ) || null;
      }

      if (!entry) continue;

      const htmlContent = entry.getData().toString('utf-8');
      const $doc = cheerio.load(htmlContent);

      $doc('script, style, noscript, nav, header, footer').remove();

      // Only use genuine heading tags from the document, never invent artificial titles
      const headingText = $doc('h1, h2, h3, h4').first().text().trim();
      const sectionTitle = headingText.length > 0 ? headingText : undefined;

      const paragraphs: string[] = [];
      $doc('h1, h2, h3, h4, h5, h6, p, blockquote, pre, li, table, figure, figcaption, img').each((_, el) => {
        const tag = el.tagName.toLowerCase();
        const $el = $doc(el);

        if (tag === 'img' || tag === 'figure' || tag === 'figcaption') {
          const caption = IllustrationHandler.extractElementCaption($el, $doc);
          if (caption) {
            paragraphs.push(caption);
          }
          return;
        }

        const text = $el.text().trim();
        if (text) {
          paragraphs.push(text);
        }
      });

      if (paragraphs.length > 0) {
        sections.push({
          title: sectionTitle,
          content: paragraphs.join('\n\n'),
        });
      }
    }

    // 5. Assemble continuous fullText preserving reading order and real sections
    const fullBlocks: string[] = [];
    if (title) fullBlocks.push(`# ${title}`);
    if (author) fullBlocks.push(`*By ${author}*`);

    for (const sec of sections) {
      if (sec.title && (!title || sec.title.toLowerCase() !== title.toLowerCase())) {
        fullBlocks.push(`## ${sec.title}`);
      }
      if (sec.content && sec.content.trim().length > 0) {
        fullBlocks.push(sec.content);
      }
    }

    return {
      title,
      author,
      language,
      chapters: sections,
      fullText: fullBlocks.join('\n\n').trim(),
    };
  }
}
