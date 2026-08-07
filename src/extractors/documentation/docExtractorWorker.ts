import { parentPort, workerData } from 'node:worker_threads';
import * as cheerio from 'cheerio';
import { DocPage, ExtractedDocDataset } from './types/index.js';
import { SectionClassifier } from './classification/sectionClassifier.js';
import { CodeBlockExtractor } from './html/codeBlockExtractor.js';
import { TableExtractor } from './html/tableExtractor.js';
import { LinkExtractor } from './html/linkExtractor.js';

const sectionClassifier = new SectionClassifier();
const codeExtractor = new CodeBlockExtractor();
const tableExtractor = new TableExtractor();
const linkExtractor = new LinkExtractor();

if (parentPort) {
  parentPort.on('message', (msg: { item: any; url: string; title: string; filename: string }) => {
    try {
      const { item, url, title } = msg;
      const rawHtml: string = item.html || item.content || item.body || '';

      if (!rawHtml) {
        parentPort?.postMessage({ status: 'skip' });
        return;
      }

      const $ = cheerio.load(rawHtml);

      const page: DocPage = {
        url,
        title: $('title').text().trim() || title,
        language: $('html').attr('lang') || 'en',
        siteName: $('meta[property="og:site_name"]').attr('content') || undefined,
      };

      const sections = sectionClassifier.extractSections($);
      const codeBlocks = codeExtractor.extractCodeBlocks($);
      const tables = tableExtractor.extractTables($);
      const links = linkExtractor.extractLinks($, url);

      const dataset: ExtractedDocDataset = {
        page,
        sections,
        codeBlocks,
        tables,
        links,
        metadata: {
          extractedAt: new Date().toISOString(),
          totalSections: sections.length,
          totalCodeBlocks: codeBlocks.length,
          totalTables: tables.length,
          totalLinks: links.length,
        },
      };

      parentPort?.postMessage({ status: 'success', dataset });
    } catch (err: any) {
      parentPort?.postMessage({ status: 'error', error: err?.message || String(err) });
    }
  });
}
