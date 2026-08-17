import * as crypto from 'node:crypto';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {
  ExtractedBookSchema,
  type BookFormat,
  type BookSourceMetadata,
  type ExtractedBook,
} from '../../plugins/books/types/index.js';
import { GutenbergCleaner } from './cleaners/gutenbergCleaner.js';
import { EpubParser } from './parsers/epubParser.js';
import { HtmlParser } from './parsers/htmlParser.js';
import { MarkdownParser } from './parsers/markdownParser.js';
import { PdfParser } from './parsers/pdfParser.js';
import { TextParser, type ParsedBookContent } from './parsers/textParser.js';

export interface BookExtractionSummary {
  totalProcessed: number;
  successful: number;
  failed: number;
  totalChapters: number;
  outputFiles: string[];
}

export class BookExtractor {
  private rawBooksDir: string;
  private outputDir: string;

  constructor(rawBooksDir: string = 'output/raw/books', outputDir: string = 'output/extracted/books') {
    this.rawBooksDir = rawBooksDir;
    this.outputDir = outputDir;
  }

  async extractAll(log: (msg: string) => void = console.log): Promise<BookExtractionSummary> {
    log('\n========================================');
    log('  Starting Generic Book Extraction');
    log('========================================');
    log(`  Raw Books Input : "${this.rawBooksDir}"`);
    log(`  Extracted Output: "${this.outputDir}"`);
    log('========================================\n');

    await fs.mkdir(this.outputDir, { recursive: true });

    // Collect all raw files (skipping .meta.json files)
    const rawFiles: Array<{ filePath: string; metaPath?: string }> = [];
    await this.collectRawFiles(this.rawBooksDir, rawFiles);

    log(`Found ${rawFiles.length} raw book file(s) to extract.`);

    // Separate standalone books from multi-volume bundles
    interface RawItem {
      filePath: string;
      metaPath?: string;
      provenance?: BookSourceMetadata;
    }

    const rawItems: RawItem[] = [];
    for (const item of rawFiles) {
      let provenance: BookSourceMetadata | undefined;
      if (item.metaPath) {
        try {
          const metaRaw = await fs.readFile(item.metaPath, 'utf-8');
          provenance = JSON.parse(metaRaw);
        } catch {}
      }
      rawItems.push({ ...item, provenance });
    }

    const standaloneItems: RawItem[] = [];
    const bundleGroups = new Map<string, RawItem[]>();

    for (const item of rawItems) {
      if (item.provenance?.bundleInfo?.bundleId) {
        const bid = item.provenance.bundleInfo.bundleId;
        if (!bundleGroups.has(bid)) {
          bundleGroups.set(bid, []);
        }
        bundleGroups.get(bid)!.push(item);
      } else {
        standaloneItems.push(item);
      }
    }

    let successful = 0;
    let failed = 0;
    let totalChapters = 0;
    const outputFiles: string[] = [];

    // 1. Process Standalone Books
    for (const item of standaloneItems) {
      const fileName = path.basename(item.filePath);
      try {
        log(`[BookExtractor] Extracting: "${fileName}"`);
        const extracted = await this.extractFile(item.filePath, item.metaPath);

        const outFileName = `${extracted.id}.json`;
        const outFilePath = path.join(this.outputDir, outFileName);

        await fs.writeFile(outFilePath, JSON.stringify(extracted, null, 2), 'utf-8');

        successful++;
        totalChapters += extracted.chapters.length;
        outputFiles.push(outFilePath);

        const unit = extracted.metadata.format === 'pdf' ? 'pages' : 'chapters/sections';
        log(`[BookExtractor] ✅ Extracted "${extracted.metadata.title || fileName}" (${extracted.chapters.length} ${unit}, ${extracted.fullText.length.toLocaleString()} chars)`);
      } catch (err: any) {
        failed++;
        log(`[BookExtractor] ❌ Failed to extract "${fileName}": ${err.message || String(err)}`);
      }
    }

    // 2. Process Multi-Volume Bundles (Merge into single logical books)
    for (const [bundleId, volumeItems] of bundleGroups.entries()) {
      const masterTitle = volumeItems[0].provenance?.bundleInfo?.masterTitle || 'Multi-Volume Book';
      log(`[BookExtractor] 📚 Merging ${volumeItems.length} volume(s) for multi-volume book: "${masterTitle}"`);

      try {
        // Sort volumes by volumeIndex
        volumeItems.sort((a, b) => {
          const idxA = a.provenance?.bundleInfo?.volumeIndex || 0;
          const idxB = b.provenance?.bundleInfo?.volumeIndex || 0;
          return idxA - idxB;
        });

        const extractedVolumes: ExtractedBook[] = [];
        for (const vItem of volumeItems) {
          const vExtracted = await this.extractFile(vItem.filePath, vItem.metaPath);
          extractedVolumes.push(vExtracted);
        }

        // Merge all volumes into a single cohesive ExtractedBook
        const mergedChapters = extractedVolumes.flatMap((vol, vIdx) => {
          const volLabel = volumeItems[vIdx].provenance?.bundleInfo?.volumeLabel || `Volume ${vIdx + 1}`;
          return vol.chapters.map((ch) => ({
            title: ch.title ? `[${volLabel}] ${ch.title}` : `[${volLabel}] Section`,
            content: ch.content,
          }));
        });

        const mergedFullText = extractedVolumes
          .map((vol, vIdx) => {
            const volLabel = volumeItems[vIdx].provenance?.bundleInfo?.volumeLabel || `Volume ${vIdx + 1}`;
            return `\n\n--- ${volLabel.toUpperCase()} ---\n\n${vol.fullText}`;
          })
          .join('\n\n')
          .trim();

        const contentSha256 = crypto.createHash('sha256').update(mergedFullText).digest('hex');
        const rawSha256 = crypto
          .createHash('sha256')
          .update(extractedVolumes.map((v) => v.provenance.rawSha256).join(':'))
          .digest('hex');

        const totalBytes = extractedVolumes.reduce((acc, v) => acc + v.provenance.fileSizeBytes, 0);
        const firstVol = extractedVolumes[0];

        const unifiedBookId = `book_${contentSha256.slice(0, 16)}`;

        const unifiedBook: ExtractedBook = {
          id: unifiedBookId,
          type: 'book',
          metadata: {
            title: masterTitle,
            author: volumeItems[0].provenance?.bundleInfo?.author || firstVol.metadata.author,
            language: firstVol.metadata.language || 'en',
            format: firstVol.metadata.format,
            contentSha256,
          },
          chapters: mergedChapters,
          fullText: mergedFullText,
          provenance: {
            sourceType: firstVol.provenance.sourceType,
            sourceUrl: firstVol.provenance.sourceUrl,
            sourcePath: firstVol.provenance.sourcePath,
            retrievedAt: firstVol.provenance.retrievedAt,
            rawSha256,
            fileSizeBytes: totalBytes,
            format: firstVol.provenance.format,
            originalFileName: `${masterTitle} (Complete ${volumeItems.length} Volumes)`,
            cleanerHint: firstVol.provenance.cleanerHint,
            bundleInfo: volumeItems[0].provenance?.bundleInfo,
            license: firstVol.provenance.license,
          },
          extractedAt: new Date().toISOString(),
        };

        const validatedUnifiedBook = ExtractedBookSchema.parse(unifiedBook);
        const outFileName = `${validatedUnifiedBook.id}.json`;
        const outFilePath = path.join(this.outputDir, outFileName);

        await fs.writeFile(outFilePath, JSON.stringify(validatedUnifiedBook, null, 2), 'utf-8');

        successful++;
        totalChapters += mergedChapters.length;
        outputFiles.push(outFilePath);

        log(`[BookExtractor] ✅ Merged "${masterTitle}" (${volumeItems.length} volumes, ${mergedChapters.length} sections, ${mergedFullText.length.toLocaleString()} chars) -> "${outFileName}"`);
      } catch (err: any) {
        failed++;
        log(`[BookExtractor] ❌ Failed to merge bundle "${masterTitle}": ${err.message || String(err)}`);
      }
    }

    const summary: BookExtractionSummary = {
      totalProcessed: standaloneItems.length + bundleGroups.size,
      successful,
      failed,
      totalChapters,
      outputFiles,
    };

    log('\n========================================');
    log('  Book Extraction Summary');
    log('========================================');
    log(`  Total Processed : ${summary.totalProcessed} (including multi-volume merged books)`);
    log(`  Successfully Extracted : ${summary.successful}`);
    log(`  Failed : ${summary.failed}`);
    log(`  Total Sections/Pages Preserved : ${summary.totalChapters}`);
    log('========================================\n');

    return summary;
  }

  async extractFile(filePath: string, metaPath?: string): Promise<ExtractedBook> {
    const buffer = await fs.readFile(filePath);
    let provenance: BookSourceMetadata | undefined;

    if (metaPath) {
      try {
        const metaRaw = await fs.readFile(metaPath, 'utf-8');
        provenance = JSON.parse(metaRaw);
      } catch {}
    }

    const format = provenance?.format || this.detectFormatFromExtension(filePath);
    const fallbackTitle = provenance?.originalFileName
      ? path.basename(provenance.originalFileName, path.extname(provenance.originalFileName))
      : path.basename(filePath, path.extname(filePath));

    // Execute format-specific parser
    let parsed: ParsedBookContent;

    switch (format) {
      case 'txt': {
        let text = buffer.toString('utf-8');
        if (provenance?.cleanerHint === 'gutenberg') {
          text = GutenbergCleaner.clean(text);
        }
        parsed = TextParser.parse(text, fallbackTitle);
        break;
      }

      case 'md': {
        const text = buffer.toString('utf-8');
        parsed = MarkdownParser.parse(text, fallbackTitle);
        break;
      }

      case 'html': {
        const html = buffer.toString('utf-8');
        parsed = HtmlParser.parse(html, fallbackTitle);
        break;
      }

      case 'epub': {
        parsed = EpubParser.parse(buffer, fallbackTitle);
        break;
      }

      case 'pdf': {
        parsed = await PdfParser.parse(buffer, fallbackTitle);
        break;
      }

      default:
        throw new Error(`Unsupported book format "${format}" for file "${filePath}"`);
    }

    if (!parsed.fullText || parsed.fullText.trim().length === 0) {
      throw new Error(`Extracted book content is empty for "${filePath}"`);
    }

    // Compute content hash on normalized fullText
    const contentSha256 = crypto.createHash('sha256').update(parsed.fullText).digest('hex');
    const rawSha256 = provenance?.rawSha256 || crypto.createHash('sha256').update(buffer).digest('hex');

    const fallbackProvenance: BookSourceMetadata = {
      sourceType: provenance?.sourceType || 'local',
      sourcePath: provenance?.sourcePath || path.resolve(filePath),
      sourceUrl: provenance?.sourceUrl,
      retrievedAt: provenance?.retrievedAt || new Date().toISOString(),
      rawSha256,
      fileSizeBytes: buffer.length,
      format,
      originalFileName: provenance?.originalFileName || path.basename(filePath),
      cleanerHint: provenance?.cleanerHint,
      license: provenance?.license,
    };

    const bookId = `book_${contentSha256.slice(0, 16)}`;

    const extractedBook: ExtractedBook = {
      id: bookId,
      type: 'book',
      metadata: {
        title: parsed.title || fallbackTitle,
        author: parsed.author,
        language: parsed.language || 'en',
        format,
        contentSha256,
      },
      chapters: parsed.chapters,
      fullText: parsed.fullText,
      provenance: fallbackProvenance,
      extractedAt: new Date().toISOString(),
    };

    return ExtractedBookSchema.parse(extractedBook);
  }

  private detectFormatFromExtension(filePath: string): BookFormat {
    const ext = path.extname(filePath).toLowerCase();
    if (ext === '.epub') return 'epub';
    if (ext === '.html' || ext === '.htm') return 'html';
    if (ext === '.md' || ext === '.markdown') return 'md';
    if (ext === '.pdf') return 'pdf';
    return 'txt';
  }

  private async collectRawFiles(
    dir: string,
    results: Array<{ filePath: string; metaPath?: string }>
  ): Promise<void> {
    try {
      const entries = await fs.readdir(dir, { withFileTypes: true });
      for (const entry of entries) {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          await this.collectRawFiles(fullPath, results);
        } else if (entry.isFile() && !entry.name.endsWith('.meta.json') && !entry.name.startsWith('.')) {
          const metaPath = path.join(dir, `${entry.name}.meta.json`);
          const metaExists = await fs.stat(metaPath).catch(() => null);
          results.push({
            filePath: fullPath,
            metaPath: metaExists ? metaPath : undefined,
          });
        }
      }
    } catch {
      // Directory may not exist yet
    }
  }
}
