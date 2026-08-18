import '../../utils/polyfill.js';
import { parentPort } from 'node:worker_threads';
import * as cheerio from 'cheerio';
import { ExtractedWikiDataset } from './types/index.js';
import { InfoboxExtractor } from './html/infoboxExtractor.js';
import { ReferenceExtractor } from './html/referenceExtractor.js';
import { CategoryExtractor } from './html/categoryExtractor.js';
import { TableExtractor } from './html/tableExtractor.js';
import { BlockClassifier } from './classification/blockClassifier.js';

const infoboxExtractor = new InfoboxExtractor();
const referenceExtractor = new ReferenceExtractor();
const categoryExtractor = new CategoryExtractor();
const tableExtractor = new TableExtractor();
const blockClassifier = new BlockClassifier();

if (parentPort) {
  parentPort.on('message', (msg: { id: number; rawItem: any }) => {
    try {
      const { id, rawItem } = msg;
      const title: string = rawItem.title || rawItem.pageTitle || 'Wikipedia Article';
      const url: string = rawItem.url || rawItem.link || `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;
      const html: string = rawItem.html || rawItem.content || rawItem.body || '';
      const pageId: number | undefined = rawItem.pageId || rawItem.pageid || rawItem.id;
      const language: string = rawItem.language || rawItem.lang || 'en';

      if (!html) {
        parentPort?.postMessage({ id, status: 'skip' });
        return;
      }

      const $ = cheerio.load(html);

      const infobox = infoboxExtractor.extractInfobox($);
      const references = referenceExtractor.extractReferences($);
      const categories = categoryExtractor.extractCategories($);
      const tables = tableExtractor.extractTables($);
      const { summary, sections } = blockClassifier.extractSectionsAndSummary(html);

      const dataset: ExtractedWikiDataset = {
        article: {
          pageId,
          title,
          url,
          language,
        },
        summary,
        sections,
        infobox,
        tables,
        references,
        categories,
        metadata: {
          extractedAt: new Date().toISOString(),
          totalSections: sections.length,
          totalTables: tables.length,
          totalReferences: references.length,
          totalCategories: categories.length,
        },
      };

      parentPort?.postMessage({ id, status: 'success', dataset });
    } catch (err: any) {
      parentPort?.postMessage({ id: msg.id, status: 'error', error: err?.message || String(err) });
    }
  });
}
