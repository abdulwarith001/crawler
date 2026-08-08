import os from 'node:os';
import fs from 'node:fs';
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

      let workerPath: string;
      let workerData: { workerPath: string } | undefined = undefined;

      const distWorkerPath = path.resolve(__dirname.replace(/\/src\//, '/dist/'), '../wikiExtractorWorker.js');

      if (!isTs && fs.existsSync(distWorkerPath)) {
        workerPath = distWorkerPath;
      } else {
        const targetWorkerPath = path.resolve(__dirname, '../wikiExtractorWorker.ts');
        workerPath = path.resolve(__dirname, './wikiWorkerBootstrap.js');
        workerData = { workerPath: targetWorkerPath };
      }

      for (let i = 0; i < this.maxWorkers; i++) {
        const worker = new Worker(workerPath, {
          workerData,
          resourceLimits: {
            maxOldGenerationSizeMb: 1024,
          },
        });

        worker.on('message', (msg: { id?: number; taskId?: number; status: string; dataset?: ExtractedWikiDataset; error?: string }) => {
          const taskId = msg.id ?? msg.taskId;
          if (taskId !== undefined) {
            const cb = this.taskCallbacks.get(taskId);
            if (cb) {
              this.taskCallbacks.delete(taskId);
              cb(msg);
            }
          }
          this.freeWorkers.push(worker);
        });

        worker.on('error', (err) => {
          console.error('❌ [WikiExtractorWorker Error]:', err);
          this.freeWorkers.push(worker);
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  public async extractArticle(task: WikiExtractionWorkerTask): Promise<ExtractedWikiDataset | null> {
    if (this.isTestEnv || this.workers.length === 0) {
      return this.extractInline(task.rawItem);
    }

    const worker = await this.getAvailableWorker();

    return new Promise((resolve) => {
      this.taskCallbacks.set(task.id, (res) => {
        if ((res.status === 'success' || res.status === 'SUCCESS') && res.dataset) {
          resolve(res.dataset);
        } else {
          resolve(null);
        }
      });

      worker.postMessage(task);
    });
  }

  private async getAvailableWorker(): Promise<Worker> {
    while (this.freeWorkers.length === 0) {
      await new Promise((res) => setTimeout(res, 5));
    }
    return this.freeWorkers.shift()!;
  }

  private extractInline(rawItem: any): ExtractedWikiDataset | null {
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
  }

  public async close(): Promise<void> {
    for (const worker of this.workers) {
      await worker.terminate();
    }
    this.workers.length = 0;
    this.freeWorkers.length = 0;
    this.taskCallbacks.clear();
  }
}
