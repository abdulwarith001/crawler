import os from 'node:os';
import fs from 'node:fs';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ExtractedFile,
  ExtractedRepoDataset,
  RepoStatistics,
} from '../types/index.js';
import { FileTypeClassifier } from '../classification/fileTypeClassifier.js';
import { LanguageDetector } from '../classification/languageDetector.js';
import { RepoClassifier } from '../classification/repoClassifier.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface GitHubExtractionWorkerTask {
  id: number;
  rawRepoItem: any;
  filename: string;
}

export class GitHubExtractorWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly freeWorkers: Worker[] = [];
  private readonly taskCallbacks = new Map<number, (res: { status: string; dataset?: ExtractedRepoDataset; error?: string }) => void>();
  private readonly maxWorkers: number;
  private readonly isTestEnv: boolean;

  private readonly fileTypeClassifier = new FileTypeClassifier();
  private readonly languageDetector = new LanguageDetector();
  private readonly repoClassifier = new RepoClassifier();

  constructor(maxWorkers = Math.min(os.cpus().length, 8)) {
    this.maxWorkers = Math.max(1, maxWorkers);
    this.isTestEnv = !!process.env.VITEST || process.env.NODE_ENV === 'test';

    if (!this.isTestEnv) {
      const isTs = __filename.endsWith('.ts');
      
      let workerPath = path.resolve(__dirname, '../githubExtractorWorker.js');
      let execArgv: string[] | undefined = undefined;

      const distWorkerPath = path.resolve(__dirname.replace(/\/src\//, '/dist/'), '../githubExtractorWorker.js');
      if (fs.existsSync(distWorkerPath)) {
        workerPath = distWorkerPath;
      } else if (isTs) {
        workerPath = path.resolve(__dirname, '../githubExtractorWorker.ts');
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

        worker.on('message', (msg: { id?: number; taskId?: number; status: string; dataset?: ExtractedRepoDataset; error?: string }) => {
          const taskId = msg.id ?? msg.taskId;
          if (taskId !== undefined) {
            const callback = this.taskCallbacks.get(taskId);
            if (callback) {
              this.taskCallbacks.delete(taskId);
              callback(msg);
            }
          }
          this.freeWorkers.push(worker);
        });

        worker.on('error', (err) => {
          console.error('❌ [GitHubExtractorWorker Error]:', err);
          this.freeWorkers.push(worker);
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  public async extractRepo(task: GitHubExtractionWorkerTask): Promise<ExtractedRepoDataset | null> {
    if (this.isTestEnv || this.workers.length === 0) {
      return this.extractInline(task.rawRepoItem, task.filename);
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

  private extractInline(rawRepoItem: any, filename?: string): ExtractedRepoDataset | null {
    if (!rawRepoItem) return null;

    let owner = rawRepoItem.owner;
    let repo = rawRepoItem.repo;

    if (!owner || !repo) {
      if (typeof rawRepoItem.repository === 'string' && rawRepoItem.repository.includes('/')) {
        const parts = rawRepoItem.repository.split('/');
        owner = parts[0];
        repo = parts[1];
      } else if (filename) {
        const baseName = path.basename(filename).replace(/\.json$/, '');
        const parts = baseName.split('_');
        if (parts.length >= 2) {
          owner = parts[0];
          repo = parts.slice(1).join('_');
        }
      }
    }

    if (!owner || !repo || !Array.isArray(rawRepoItem.files)) {
      return null;
    }

    const extractedFiles: ExtractedFile[] = [];
    let totalSizeBytes = 0;

    const stats: RepoStatistics = {
      totalFiles: 0,
      sourceFiles: 0,
      testFiles: 0,
      configFiles: 0,
      docFiles: 0,
      exampleFiles: 0,
      scriptFiles: 0,
      assetFiles: 0,
      generatedFiles: 0,
      binaryFiles: 0,
      unknownFiles: 0,
      totalSizeBytes: 0,
    };

    for (const file of rawRepoItem.files) {
      const filePath: string = file.path || file.name || '';
      const rawContent: string = file.content || '';
      const size: number = file.size || file.sizeBytes || Buffer.byteLength(rawContent, 'utf-8');
      const ext = path.extname(filePath).toLowerCase();

      const language = this.languageDetector.detectLanguage(filePath);
      const fileType = this.fileTypeClassifier.classify(filePath);

      extractedFiles.push({
        path: filePath,
        language,
        extension: ext,
        type: fileType,
        size,
        content: rawContent,
      });

      totalSizeBytes += size;
      stats.totalFiles++;

      switch (fileType) {
        case 'source':
          stats.sourceFiles++;
          break;
        case 'test':
          stats.testFiles++;
          break;
        case 'configuration':
          stats.configFiles++;
          break;
        case 'documentation':
          stats.docFiles++;
          break;
        case 'example':
          stats.exampleFiles++;
          break;
        case 'script':
          stats.scriptFiles++;
          break;
        case 'asset':
          stats.assetFiles++;
          break;
        case 'generated':
          stats.generatedFiles++;
          break;
        case 'binary':
          stats.binaryFiles++;
          break;
        default:
          stats.unknownFiles++;
          break;
      }
    }

    stats.totalSizeBytes = totalSizeBytes;
    const metadata = this.repoClassifier.classify(owner, repo, extractedFiles);

    return {
      repository: metadata,
      files: extractedFiles,
      statistics: stats,
      extractedAt: new Date().toISOString(),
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
