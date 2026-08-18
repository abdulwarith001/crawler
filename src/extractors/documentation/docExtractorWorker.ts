import '../../utils/polyfill.js';
import { parentPort } from 'node:worker_threads';
import * as cheerio from 'cheerio';
import { DocPage, ExtractedDocDataset } from './types/index.js';
import { SectionClassifier } from './classification/sectionClassifier.js';
import { CodeBlockExtractor } from './html/codeBlockExtractor.js';
import { TableExtractor } from './html/tableExtractor.js';
import { LinkExtractor } from './html/linkExtractor.js';
import { LanguageFilter } from '../../plugins/documentation/filters/languageFilter.js';

const sectionClassifier = new SectionClassifier();
const codeExtractor = new CodeBlockExtractor();
const tableExtractor = new TableExtractor();
const linkExtractor = new LinkExtractor();
const languageFilter = new LanguageFilter();

const ignoredPaths: string[] = [
  '/assets/', '/static/', '/css/', '/js/', '/vendor/', '/dist/', '/build/',
  '/archive/', '/v1/', '/v2/', '/v3/', '/v4/', '/old/', '/legacy/',
  '/search', '/login', '/signup', '/register', '/logout', '/account',
  '/billing', '/pricing', '/privacy', '/terms', '/legal', '/security',
  '/status', '/support', '/contact', '/blog/', '/news/', '/press/',
  '/about', '/careers', '/jobs', '/team', '/events', '/community',
];

function cleanTitleString(raw: string): string {
  if (!raw) return 'Documentation';
  return raw
    .replace(/(MDN)+/gi, 'MDN')
    .replace(/MDNMDN[A-Za-z]*/gi, 'MDN')
    .replace(/\s+/g, ' ')
    .trim();
}

if (parentPort) {
  parentPort.on('message', (msg: { id: number; item: any; url: string; title: string }) => {
    let taskId = msg.id;
    try {
      const { item, url, title } = msg;
      const rawHtml: string = item.html || item.content || item.body || '';

      if (!rawHtml) {
        parentPort?.postMessage({ id: taskId, status: 'skip' });
        return;
      }

      // 1. Language Filter Check
      const langResult = languageFilter.shouldKeep(url);
      if (!langResult.allowed) {
        parentPort?.postMessage({ id: taskId, status: 'skip' });
        return;
      }

      // 2. Ignored Path Check
      const lowerUrl = url.toLowerCase();
      const shouldIgnorePath = ignoredPaths.some((ignored) => lowerUrl.includes(ignored.toLowerCase()));
      if (shouldIgnorePath || /\/\d+\.\d+(\.\d+)?\//.test(url)) {
        parentPort?.postMessage({ id: taskId, status: 'skip' });
        return;
      }

      const $ = cheerio.load(rawHtml);
      // Remove non-content asset tags & line number gutter elements
      $('style, script, noscript, svg, .line-numbers, .line-number, .line-num, .lineno, .src-line-numbers').remove();

      const extractedTitle = $('title').text().trim() || $('h1').first().text().trim() || title;

      const page: DocPage = {
        url,
        title: cleanTitleString(extractedTitle),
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

      parentPort?.postMessage({ id: taskId, status: 'success', dataset });
    } catch (err: any) {
      parentPort?.postMessage({ id: taskId, status: 'error', error: err.message });
    }
  });
}
