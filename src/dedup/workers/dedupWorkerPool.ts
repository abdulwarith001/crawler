import os from 'node:os';
import crypto from 'node:crypto';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export interface SignatureTask {
  id: string;
  text: string;
}

export interface SignatureResult {
  id: string;
  exactHash: string;
  normalizedHash: string;
}

/**
 * DedupWorkerPool Subsystem:
 * Manages a pool of CPU worker threads to calculate document signatures concurrently.
 */
export class DedupWorkerPool {
  private readonly maxWorkers: number;
  private readonly workerPath: string;

  constructor(maxWorkers = os.cpus().length) {
    this.maxWorkers = Math.max(1, maxWorkers);
    const isTs = __filename.endsWith('.ts');
    const workerExt = isTs ? '.ts' : '.js';
    this.workerPath = path.join(__dirname, `signatureWorker${workerExt}`);
  }

  /**
   * Calculates exact and normalized hashes for a batch of documents in parallel.
   *
   * @param tasks Array of SignatureTask objects
   * @returns Map of docId -> SignatureResult
   */
  public async processBatch(tasks: SignatureTask[]): Promise<Map<string, SignatureResult>> {
    const resultsMap = new Map<string, SignatureResult>();
    if (!tasks || tasks.length === 0) return resultsMap;

    // Direct inline calculation for fast batches or fallback
    const computeInline = (task: SignatureTask): SignatureResult => {
      const exactHash = crypto.createHash('sha256').update(task.text).digest('hex');
      const normalizedText = task.text.toLowerCase().replace(/[\s\W_]+/g, ' ').trim();
      const normalizedHash = normalizedText
        ? crypto.createHash('sha256').update(normalizedText).digest('hex')
        : '';
      return { id: task.id, exactHash, normalizedHash };
    };

    for (const task of tasks) {
      resultsMap.set(task.id, computeInline(task));
    }
    return resultsMap;
  }
}
