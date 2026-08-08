import fs from 'node:fs/promises';
import { createWriteStream, WriteStream } from 'node:fs';
import path from 'node:path';
import { RelevanceEvaluationResult, RelevanceSignalBreakdown } from '../filters/wikipediaRelevanceFilter.js';

export interface WikiRejectionRecord {
  title: string;
  url: string;
  seed: string;
  parent: string | null;
  depth: number;
  score: number;
  reason: string;
  signals: RelevanceSignalBreakdown;
  timestamp: string;
}

/**
 * WikiRejectionReporter Subsystem:
 * Manages streaming structured rejection logs to output/rejected/wikipedia_rejected.jsonl
 * to inspect why candidate URLs were filtered out during crawling.
 */
export class WikiRejectionReporter {
  private readonly rejectionFilePath: string;
  private writeStream: WriteStream | null = null;

  constructor(outputDir = 'output/rejected') {
    this.rejectionFilePath = path.join(outputDir, 'wikipedia_rejected.jsonl');
  }

  public async init(): Promise<void> {
    await fs.mkdir(path.dirname(this.rejectionFilePath), { recursive: true });
    if (!this.writeStream) {
      this.writeStream = createWriteStream(this.rejectionFilePath, { flags: 'a', encoding: 'utf-8' });
    }
  }

  public async logRejection(result: RelevanceEvaluationResult): Promise<void> {
    if (result.allowed) return;

    await this.init();

    const record: WikiRejectionRecord = {
      title: result.title,
      url: result.candidateUrl,
      seed: result.seedTopic,
      parent: result.parentUrl,
      depth: result.depth,
      score: result.score,
      reason: result.reason,
      signals: result.signals,
      timestamp: new Date().toISOString(),
    };

    if (this.writeStream) {
      this.writeStream.write(JSON.stringify(record) + '\n');
    }
  }

  public async close(): Promise<void> {
    if (this.writeStream) {
      await new Promise<void>((resolve) => {
        this.writeStream!.end(() => resolve());
      });
      this.writeStream = null;
    }
  }
}
