import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as cheerio from 'cheerio';
import { DocPage, ExtractedDocDataset } from '../types/index.js';
import { SectionClassifier } from '../classification/sectionClassifier.js';
import { CodeBlockExtractor } from '../html/codeBlockExtractor.js';
import { TableExtractor } from '../html/tableExtractor.js';
import { LinkExtractor } from '../html/linkExtractor.js';
import { LanguageFilter } from '../../../plugins/documentation/filters/languageFilter.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface ExtractionWorkerTask {
  id: number;
  item: any;
  url: string;
  title: string;
}

export class DocExtractorWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly freeWorkers: Worker[] = [];
  private readonly taskCallbacks = new Map<number, (res: { status: string; dataset?: ExtractedDocDataset; error?: string }) => void>();
  private readonly maxWorkers: number;
  private readonly isTestEnv: boolean;

  private readonly sectionClassifier = new SectionClassifier();
  private readonly codeExtractor = new CodeBlockExtractor();
  private readonly tableExtractor = new TableExtractor();
  private readonly linkExtractor = new LinkExtractor();
  private readonly languageFilter = new LanguageFilter();

  private readonly ignoredPaths: string[] = [
    '/assets/', '/static/', '/css/', '/js/', '/vendor/', '/dist/', '/build/',
    '/archive/', '/v1/', '/v2/', '/v3/', '/v4/', '/old/', '/legacy/',
    '/search', '/login', '/signup', '/register', '/logout', '/account',
    '/billing', '/pricing', '/privacy', '/terms', '/legal', '/security',
    '/status', '/support', '/contact', '/blog/', '/news/', '/press/',
    '/about', '/careers', '/jobs', '/team', '/events', '/community',
  ];

  constructor(maxWorkers = Math.min(os.cpus().length, 8)) {
    this.maxWorkers = Math.max(1, maxWorkers);
    this.isTestEnv = !!process.env.VITEST || process.env.NODE_ENV === 'test';

    if (!this.isTestEnv) {
      const isTs = __filename.endsWith('.ts');
      const workerExt = isTs ? '.ts' : '.js';
      const workerPath = path.resolve(__dirname, `../docExtractorWorker${workerExt}`);

      let tsxPath = 'tsx';
      try {
        tsxPath = import.meta.resolve('tsx');
      } catch {
        tsxPath = 'tsx';
      }

      const execArgv = isTs
        ? (process.execArgv.length > 0 ? process.execArgv : ['--no-warnings', '--import', tsxPath])
        : undefined;

      for (let i = 0; i < this.maxWorkers; i++) {
        const worker = new Worker(workerPath, {
          execArgv,
          resourceLimits: {
            maxOldGenerationSizeMb: 1024,
          },
        });

        worker.on('message', (msg: { id: number; status: string; dataset?: ExtractedDocDataset; error?: string }) => {
          const callback = this.taskCallbacks.get(msg.id);
          if (callback) {
            this.taskCallbacks.delete(msg.id);
            callback(msg);
          }
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        worker.on('error', (err) => {
          console.error(`❌ [DocExtractorWorker Error]:`, err);
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  private pendingQueue: Array<{ task: ExtractionWorkerTask; resolve: (res: any) => void }> = [];

  private drainQueue() {
    while (this.pendingQueue.length > 0 && this.freeWorkers.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const next = this.pendingQueue.shift()!;
      this.taskCallbacks.set(next.task.id, next.resolve);
      worker.postMessage(next.task);
    }
  }

  public extractPage(task: ExtractionWorkerTask): Promise<ExtractedDocDataset | null> {
    if (this.isTestEnv) {
      return Promise.resolve(this.extractPageInline(task));
    }

    return new Promise((resolve) => {
      const handleResult = (res: { status: string; dataset?: ExtractedDocDataset }) => {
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

  private extractPageInline(task: ExtractionWorkerTask): ExtractedDocDataset | null {
    try {
      const { item, url, title } = task;
      const rawHtml: string = item.html || item.content || item.body || '';
      if (!rawHtml) return null;

      const langResult = this.languageFilter.shouldKeep(url);
      if (!langResult.allowed) return null;

      const lowerUrl = url.toLowerCase();
      const shouldIgnorePath = this.ignoredPaths.some((ignored) => lowerUrl.includes(ignored.toLowerCase()));
      if (shouldIgnorePath || /\/\d+\.\d+(\.\d+)?\//.test(url)) return null;

      const $ = cheerio.load(rawHtml);

      const page: DocPage = {
        url,
        title: $('title').text().trim() || title,
        language: $('html').attr('lang') || 'en',
        siteName: $('meta[property="og:site_name"]').attr('content') || undefined,
      };

      const sections = this.sectionClassifier.extractSections($);
      const codeBlocks = this.codeExtractor.extractCodeBlocks($);
      const tables = this.tableExtractor.extractTables($);
      const links = this.linkExtractor.extractLinks($, url);

      return {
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
    } catch {
      return null;
    }
  }

  public async terminate(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
