import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { LanguageDetector } from '../classification/languageDetector.js';
import { FileTypeClassifier } from '../classification/fileTypeClassifier.js';
import { RepoClassifier } from '../classification/repoClassifier.js';
import {
  ExtractedFile,
  ExtractedRepoDataset,
  RepoStatistics,
} from '../types/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface GitHubWorkerTask {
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

  private readonly languageDetector = new LanguageDetector();
  private readonly fileTypeClassifier = new FileTypeClassifier();
  private readonly repoClassifier = new RepoClassifier();

  constructor(maxWorkers = Math.min(os.cpus().length, 8)) {
    this.maxWorkers = Math.max(1, maxWorkers);
    this.isTestEnv = !!process.env.VITEST || process.env.NODE_ENV === 'test';

    if (!this.isTestEnv) {
      const isTs = __filename.endsWith('.ts');
      const workerExt = isTs ? '.ts' : '.js';
      const workerPath = path.resolve(__dirname, `../githubExtractorWorker${workerExt}`);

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

        worker.on('message', (msg: { id: number; status: string; dataset?: ExtractedRepoDataset; error?: string }) => {
          const callback = this.taskCallbacks.get(msg.id);
          if (callback) {
            this.taskCallbacks.delete(msg.id);
            callback(msg);
          }
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        worker.on('error', (err) => {
          console.error(`❌ [GitHubExtractorWorker Error]:`, err);
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  private pendingQueue: Array<{ task: GitHubWorkerTask; resolve: (res: any) => void }> = [];

  private drainQueue() {
    while (this.pendingQueue.length > 0 && this.freeWorkers.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const next = this.pendingQueue.shift()!;
      this.taskCallbacks.set(next.task.id, next.resolve);
      worker.postMessage(next.task);
    }
  }

  public extractRepo(task: GitHubWorkerTask): Promise<ExtractedRepoDataset | null> {
    if (this.isTestEnv) {
      return Promise.resolve(this.extractRepoInline(task));
    }

    return new Promise((resolve) => {
      const handleResult = (res: { status: string; dataset?: ExtractedRepoDataset }) => {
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

  private extractRepoInline(task: GitHubWorkerTask): ExtractedRepoDataset | null {
    try {
      const { rawRepoItem } = task;
      let owner = rawRepoItem.owner;
      let repo = rawRepoItem.repo;

      if (!owner || !repo) {
        if (typeof rawRepoItem.repository === 'string' && rawRepoItem.repository.includes('/')) {
          const parts = rawRepoItem.repository.split('/');
          owner = parts[0];
          repo = parts[1];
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

        const language = this.languageDetector.detectLanguage(filePath);
        const fileType = this.fileTypeClassifier.classify(filePath);
        const extension = filePath.includes('.') ? `.${filePath.split('.').pop()}` : '';

        extractedFiles.push({
          path: filePath,
          language,
          extension,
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
        statistics: stats,
        files: extractedFiles,
        extractedAt: new Date().toISOString(),
      };
    } catch {
      return null;
    }
  }

  public async terminate(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
