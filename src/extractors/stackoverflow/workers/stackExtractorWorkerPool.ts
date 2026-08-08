import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { StackQuestion, StackCodeBlock, ExtractedStackDataset } from '../types/index.js';
import { CodeExtractor } from '../classification/codeExtractor.js';
import { QAClassifier } from '../classification/qaClassifier.js';
import { TopicDetector } from '../classification/topicDetector.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface StackExtractionWorkerTask {
  id: number;
  rawItem: any;
}

export class StackExtractorWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly freeWorkers: Worker[] = [];
  private readonly taskCallbacks = new Map<number, (res: { status: string; dataset?: ExtractedStackDataset; error?: string }) => void>();
  private readonly maxWorkers: number;
  private readonly isTestEnv: boolean;

  private readonly codeExtractor = new CodeExtractor();
  private readonly qaClassifier = new QAClassifier();
  private readonly topicDetector = new TopicDetector();

  constructor(maxWorkers = Math.min(os.cpus().length, 8)) {
    this.maxWorkers = Math.max(1, maxWorkers);
    this.isTestEnv = !!process.env.VITEST || process.env.NODE_ENV === 'test';

    if (!this.isTestEnv) {
      const isTs = __filename.endsWith('.ts');
      const workerExt = isTs ? '.ts' : '.js';
      const workerPath = path.resolve(__dirname, `../stackExtractorWorker${workerExt}`);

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

        worker.on('message', (msg: { id: number; status: string; dataset?: ExtractedStackDataset; error?: string }) => {
          const callback = this.taskCallbacks.get(msg.id);
          if (callback) {
            this.taskCallbacks.delete(msg.id);
            callback(msg);
          }
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        worker.on('error', (err) => {
          console.error(`❌ [StackExtractorWorker Error]:`, err);
          this.freeWorkers.push(worker);
          this.drainQueue();
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  private pendingQueue: Array<{ task: StackExtractionWorkerTask; resolve: (res: any) => void }> = [];

  private drainQueue() {
    while (this.pendingQueue.length > 0 && this.freeWorkers.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const next = this.pendingQueue.shift()!;
      this.taskCallbacks.set(next.task.id, next.resolve);
      worker.postMessage(next.task);
    }
  }

  public extractQuestion(task: StackExtractionWorkerTask): Promise<ExtractedStackDataset | null> {
    if (this.isTestEnv) {
      return Promise.resolve(this.extractQuestionInline(task));
    }

    return new Promise((resolve) => {
      const handleResult = (res: { status: string; dataset?: ExtractedStackDataset }) => {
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

  private extractQuestionInline(task: StackExtractionWorkerTask): ExtractedStackDataset | null {
    try {
      const { rawItem } = task;
      const questionId: number = rawItem.question_id || rawItem.id || 0;
      if (!questionId) return null;

      const title: string = rawItem.title || 'Stack Overflow Question';
      const body: string = rawItem.body || rawItem.html || rawItem.content || '';
      const score: number = rawItem.score || 0;
      const views: number = rawItem.view_count || rawItem.views || 0;
      const tags: string[] = Array.isArray(rawItem.tags) ? rawItem.tags : [];
      const createdAt = rawItem.creation_date
        ? new Date(rawItem.creation_date * 1000).toISOString()
        : rawItem.createdAt || new Date().toISOString();

      const owner = this.qaClassifier.parseUser(rawItem.owner);
      const { acceptedAnswer, answers, allComments } = this.qaClassifier.classifyAnswersAndComments(rawItem);
      const detection = this.topicDetector.detect(tags, title, body);

      const question: StackQuestion = {
        id: questionId,
        title,
        body,
        score,
        views,
        tags,
        owner,
        createdAt,
        detectedLanguage: detection.detectedLanguage,
        detectedFramework: detection.detectedFramework,
        questionType: detection.questionType,
        difficulty: detection.difficulty,
        apiLibrary: detection.apiLibrary,
      };

      const questionCodeBlocks = this.codeExtractor.extractCodeBlocks(body);
      let answerCodeBlocks: StackCodeBlock[] = [];

      if (acceptedAnswer) {
        const blocks = this.codeExtractor.extractCodeBlocks(acceptedAnswer.body);
        answerCodeBlocks = answerCodeBlocks.concat(blocks);
      }

      for (const ans of answers) {
        if (!acceptedAnswer || ans.id !== acceptedAnswer.id) {
          const blocks = this.codeExtractor.extractCodeBlocks(ans.body);
          answerCodeBlocks = answerCodeBlocks.concat(blocks);
        }
      }

      const allCodeBlocks = [...questionCodeBlocks, ...answerCodeBlocks];
      const totalAnswersCount = acceptedAnswer && !answers.some((a) => a.id === acceptedAnswer.id)
        ? answers.length + 1
        : Math.max(answers.length, acceptedAnswer ? 1 : 0);

      return {
        question,
        acceptedAnswer,
        answers,
        comments: allComments,
        codeBlocks: allCodeBlocks,
        metadata: {
          extractedAt: new Date().toISOString(),
          totalAnswers: totalAnswersCount,
          totalComments: allComments.length,
          totalCodeBlocks: allCodeBlocks.length,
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
