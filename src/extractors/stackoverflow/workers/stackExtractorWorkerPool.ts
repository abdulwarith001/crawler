import os from 'node:os';
import fs from 'node:fs';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CodeExtractor } from '../classification/codeExtractor.js';
import { QAClassifier } from '../classification/qaClassifier.js';
import { TopicDetector } from '../classification/topicDetector.js';
import {
  ExtractedStackDataset,
  StackQuestion,
  StackCodeBlock,
} from '../types/index.js';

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
      
      let workerPath = path.resolve(__dirname, '../stackExtractorWorker.js');
      let execArgv: string[] | undefined = undefined;

      const distWorkerPath = path.resolve(__dirname.replace(/\/src\//, '/dist/'), '../stackExtractorWorker.js');
      if (fs.existsSync(distWorkerPath)) {
        workerPath = distWorkerPath;
      } else if (isTs) {
        workerPath = path.resolve(__dirname, '../stackExtractorWorker.ts');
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

        worker.on('message', (msg: { id?: number; taskId?: number; status: string; dataset?: ExtractedStackDataset; error?: string }) => {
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
          console.error('❌ [StackExtractorWorker Error]:', err);
          this.freeWorkers.push(worker);
        });

        this.workers.push(worker);
        this.freeWorkers.push(worker);
      }
    }
  }

  public async extractQuestion(task: StackExtractionWorkerTask): Promise<ExtractedStackDataset | null> {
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

  private extractInline(rawItem: any): ExtractedStackDataset | null {
    if (!rawItem) return null;

    const questionId: number = rawItem.question_id || rawItem.id || 0;
    if (!questionId) return null;

    const title: string = rawItem.title || 'Stack Overflow Question';
    const body: string = rawItem.body || '';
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
      const blocks = this.codeExtractor.extractCodeBlocks(ans.body);
      answerCodeBlocks = answerCodeBlocks.concat(blocks);
    }

    const allCodeBlocks = questionCodeBlocks.concat(answerCodeBlocks);
    const totalAnswersCount = (acceptedAnswer ? 1 : 0) + answers.length;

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
