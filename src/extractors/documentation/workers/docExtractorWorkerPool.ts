import os from 'node:os';
import fs from 'node:fs';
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

export interface DocExtractionWorkerTask {
  id: number;
  item: any;
  url: string;
  title: string;
}

export class DocExtractorWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly freeWorkers: Worker[] = [];
  private readonly taskCallbacks = new Map<
    number,
    (res: { status: string; dataset?: ExtractedDocDataset; error?: string }) => void
  >();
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
      
      let workerPath = path.resolve(__dirname, '../docExtractorWorker.js');
      let execArgv: string[] | undefined = undefined;

      const distWorkerPath = path.resolve(__dirname.replace(/\/src\//, '/dist/'), '../docExtractorWorker.js');
      if (fs.existsSync(distWorkerPath)) {
        workerPath = distWorkerPath;
      } else if (isTs) {
        workerPath = path.resolve(__dirname, '../docExtractorWorker.ts');
        let tsxUrl = 'tsx';
        try {
          tsxUrl = import.meta.resolve('tsx');
        } catch {
          tsxUrl = 'tsx';
        }
        execArgv = ['--no-warnings', '--import', tsxUrl];
      }

      for (let i = 0; i < this.maxWorkers; i++) {
        const worker = new Worker(workerPath, {
          execArgv,
          resourceLimits: {
            maxOldGenerationSizeMb: 1024,
          },
        });

        worker.on(
          'message',
          (msg: {
            id?: number;
            taskId?: number;
            status: string;
            dataset?: ExtractedDocDataset;
            error?: string;
          }) => {
            const taskId = msg.id ?? msg.taskId;
            if (taskId !== undefined) {
              const cb = this.taskCallbacks.get(taskId);
              if (cb) {
                this.taskCallbacks.delete(taskId);
                cb(msg);
              }
            }
            this.freeWorkers.push(worker);
          }
        );

        worker.on('error', (err) => {
          console.error('❌ [DocExtractorWorker Error]:', err);
          this.freeWorkers.push(worker);
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  public async extractPage(task: DocExtractionWorkerTask): Promise<ExtractedDocDataset | null> {
    if (this.isTestEnv || this.workers.length === 0) {
      return this.extractInline(task.item, task.url, task.title);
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

  private extractInline(item: any, url: string, title: string): ExtractedDocDataset | null {
    const rawHtml: string = item.html || item.content || item.body || '';
    if (!rawHtml) return null;

    const langResult = this.languageFilter.shouldKeep(url);
    if (!langResult.allowed) return null;

    const lowerUrl = url.toLowerCase();
    const shouldIgnorePath = this.ignoredPaths.some((ignored) => lowerUrl.includes(ignored.toLowerCase()));
    if (shouldIgnorePath || /\/\d+\.\d+(\.\d+)?\//.test(url)) return null;

    const $ = cheerio.load(rawHtml);
    $('style, script, noscript, svg, .line-numbers, .line-number, .line-num, .lineno, .src-line-numbers').remove();

    const extractedTitle = $('title').text().trim() || $('h1').first().text().trim() || item.title || title;
    const cleanTitle = (raw: string) => raw.replace(/(MDN)+/gi, 'MDN').replace(/MDNMDN[A-Za-z]*/gi, 'MDN').replace(/\s+/g, ' ').trim();

    const page: DocPage = {
      url,
      title: cleanTitle(extractedTitle),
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
