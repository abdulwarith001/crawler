import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as cheerio from 'cheerio';
import { ExtractedWikiDataset } from '../types/index.js';
import { InfoboxExtractor } from '../html/infoboxExtractor.js';
import { ReferenceExtractor } from '../html/referenceExtractor.js';
import { CategoryExtractor } from '../html/categoryExtractor.js';
import { TableExtractor } from '../html/tableExtractor.js';
import { BlockClassifier } from '../classification/blockClassifier.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface WikiExtractionWorkerTask {
  id: number;
  rawItem: any;
}

export class WikiExtractorWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly freeWorkers: Worker[] = [];
  private readonly taskCallbacks = new Map<number, (res: { status: string; dataset?: ExtractedWikiDataset; error?: string }) => void>();
  private readonly maxWorkers: number;
  private readonly isTestEnv: boolean;

  private readonly infoboxExtractor = new InfoboxExtractor();
  private readonly referenceExtractor = new ReferenceExtractor();
  private readonly categoryExtractor = new CategoryExtractor();
  private readonly tableExtractor = new TableExtractor();
  private readonly blockClassifier = new BlockClassifier();

  constructor(maxWorkers = Math.min(os.cpus().length, 8)) {
    this.maxWorkers = Math.max(1, maxWorkers);
    this.isTestEnv = !!process.env.VITEST || process.env.NODE_ENV === 'test';

    if (!this.isTestEnv) {
      const isTs = __filename.endsWith('.ts');
      const workerExt = isTs ? '.ts' : '.js';
      const workerPath = path.resolve(__dirname, `../wikiExtractorWorker${workerExt}`);

      let tsxRegisterUrl = 'tsx';
      try {
        tsxRegisterUrl = import.meta.resolve('tsx');
      } catch {
        tsxRegisterUrl = 'tsx';
      }

      const execArgv = isTs
        ? ['--no-warnings', '--import', tsxRegisterUrl]
        : undefined;

      for (let i = 0; i < this.maxWorkers; i++) {
        const worker = new Worker(workerPath, {
          execArgv,
          resourceLimits: {
            maxOldGenerationSizeMb: 1024,
          },
        });

        worker.on('message', (msg: { id: number; status: string; dataset?: ExtractedWikiDataset; error?: string }) => {
          const callback = this.taskCallbacks.get(msg.id);
          if (callback) {
            this.taskCallbacks.delete(msg.id);
            callback(msg);
          }
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        worker.on('error', (err) => {
          console.error(`❌ [WikiExtractorWorker Error]:`, err);
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  private pendingQueue: Array<{ task: WikiExtractionWorkerTask; resolve: (res: any) => void }> = [];

  private drainQueue() {
    while (this.pendingQueue.length > 0 && this.freeWorkers.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const next = this.pendingQueue.shift()!;
      this.taskCallbacks.set(next.task.id, next.resolve);
      worker.postMessage(next.task);
    }
  }

  public extractArticle(task: WikiExtractionWorkerTask): Promise<ExtractedWikiDataset | null> {
    if (this.isTestEnv) {
      return Promise.resolve(this.extractArticleInline(task));
    }

    return new Promise((resolve) => {
      const handleResult = (res: { status: string; dataset?: ExtractedWikiDataset }) => {
        if (res.status === 'success' && res.dataset) {
          resolve(res.dataset);
        } else {
          resolve(null);
        }
      };

      this.pendingQueue.push({ task, resolve: handleResult });
      this.drainQueue();
    });
  }

  private extractArticleInline(task: WikiExtractionWorkerTask): ExtractedWikiDataset | null {
    try {
      const { rawItem } = task;
      const title: string = rawItem.title || rawItem.pageTitle || 'Wikipedia Article';
      const url: string = rawItem.url || rawItem.link || `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;
      const html: string = rawItem.html || rawItem.content || rawItem.body || '';
      const pageId: number | undefined = rawItem.pageId || rawItem.pageid || rawItem.id;
      const language: string = rawItem.language || rawItem.lang || 'en';

      if (!html) return null;

      const $ = cheerio.load(html);

      const infobox = this.infoboxExtractor.extractInfobox($);
      const references = this.referenceExtractor.extractReferences($);
      const categories = this.categoryExtractor.extractCategories($);
      const tables = this.tableExtractor.extractTables($);
      const { summary, sections } = this.blockClassifier.extractSectionsAndSummary(html);

      return {
        article: {
          title,
          url,
          pageId,
          language,
        },
        summary,
        sections,
        infobox: infobox || undefined,
        tables,
        categories,
        references,
        metadata: {
          extractedAt: new Date().toISOString(),
          totalSections: sections.length,
          totalTables: tables.length,
          totalReferences: references.length,
          totalCategories: categories.length,
        },
      };
    } catch {
      return null;
    }
  }

  public async terminate(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
