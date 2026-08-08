import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ExtractedRepoDataset, ExtractedFile, RepoStatistics } from '../types/index.js';
import { LanguageDetector } from '../classification/languageDetector.js';
import { FileTypeClassifier } from '../classification/fileTypeClassifier.js';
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

  private pendingQueue: Array<{ task: GitHubExtractionWorkerTask; resolve: (res: any) => void }> = [];

  private drainQueue() {
    while (this.pendingQueue.length > 0 && this.freeWorkers.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const next = this.pendingQueue.shift()!;
      this.taskCallbacks.set(next.task.id, next.resolve);
      worker.postMessage(next.task);
    }
  }

  public extractRepo(task: GitHubExtractionWorkerTask): Promise<ExtractedRepoDataset | null> {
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

  private extractRepoInline(task: GitHubExtractionWorkerTask): ExtractedRepoDataset | null {
    try {
      const { rawRepoItem } = task;
      let owner = rawRepoItem.owner;
      let repo = rawRepoItem.repo;

      if (!owner || !repo) {
        const repoName = rawRepoItem.repository || rawRepoItem.name || rawRepoItem.repoName || '';
        if (typeof repoName === 'string' && repoName.includes('/')) {
          const parts = repoName.split('/');
          owner = parts[0];
          repo = parts[1];
        } else if (typeof repoName === 'string' && repoName.length > 0) {
          owner = 'unknown';
          repo = repoName;
        }
      }

      if (!owner || !repo || !Array.isArray(rawRepoItem.files)) {
        return null;
      }

      const filesInput = rawRepoItem.files;
      const extractedFiles: ExtractedFile[] = [];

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

      for (const file of filesInput) {
        const filePath: string = file.path || file.name || file.relativePath || '';
        const rawContent: string = typeof file.content === 'string' ? file.content : '';
        const size: number = typeof file.size === 'number' ? file.size : Buffer.byteLength(rawContent, 'utf-8');
        const ext = path.extname(filePath).toLowerCase();

        const language = file.language || this.languageDetector.detectLanguage(filePath);
        const fileType = this.fileTypeClassifier.classify(filePath);

        stats.totalFiles++;
        stats.totalSizeBytes += size;

        if (fileType === 'source') stats.sourceFiles++;
        else if (fileType === 'test') stats.testFiles++;
        else if (fileType === 'configuration') stats.configFiles++;
        else if (fileType === 'documentation') stats.docFiles++;
        else if (fileType === 'example') stats.exampleFiles++;
        else if (fileType === 'script') stats.scriptFiles++;
        else if (fileType === 'asset') stats.assetFiles++;
        else if (fileType === 'generated') stats.generatedFiles++;
        else if (fileType === 'binary') stats.binaryFiles++;
        else stats.unknownFiles++;

        extractedFiles.push({
          path: filePath,
          language,
          extension: ext,
          type: fileType,
          size,
          content: rawContent,
        });
      }

      const repository = this.repoClassifier.classify(owner, repo, extractedFiles);

      return {
        repository,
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
