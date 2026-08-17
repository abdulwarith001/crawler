import fs from 'fs/promises';
import { createWriteStream, WriteStream } from 'fs';
import path from 'path';
import crypto from 'crypto';
import type { CommonCrawlConfig, RetainedCommonCrawlDocument } from '../types/index.js';

export interface IngestionMetrics {
  wetFilesProcessed: number;
  totalWetFiles: number;
  warcRecordsScanned: number;
  docsRetained: number;
  docsRejected: number;
  exactDuplicateHashes: number;
  totalChars: number;
  totalWords: number;
  totalTokens: number;
  avgQualityScore: number;
  currentThroughputTokensSec: number;
  currentThroughputTokensHour: number;
  elapsedSeconds: number;
  shardsCount: number;
}

export class ShardedWriter {
  private config: CommonCrawlConfig;
  private currentShardIndex: number;
  private currentShardDocCount: number;
  private currentShardBytes: number;
  private currentWriteStream: WriteStream | null = null;
  private seenHashes = new Set<string>();
  private writeMutex: Promise<void> = Promise.resolve();

  // Aggregate Metrics Tracker
  public warcRecordsScanned = 0;
  public docsRetained = 0;
  public docsRejected = 0;
  public totalChars = 0;
  public totalWords = 0;
  public totalTokens = 0;
  public exactDuplicateHashes = 0;
  private qualityScoreSum = 0;
  private startTime = Date.now();

  constructor(config: CommonCrawlConfig, startShardIndex: number = 1) {
    this.config = config;
    this.currentShardIndex = startShardIndex;
    this.currentShardDocCount = 0;
    this.currentShardBytes = 0;
  }

  public async init(): Promise<void> {
    await fs.mkdir(this.config.outputDir, { recursive: true });
    await this.rotateShard();
  }

  /**
   * Computes deterministic SHA-256 hash of normalized document text.
   */
  public static computeHash(text: string): string {
    return crypto.createHash('sha256').update(text.trim().toLowerCase()).digest('hex');
  }

  /**
   * Writes a retained document to the active shard in a thread-safe mutex queue.
   */
  public async writeDocument(
    url: string,
    title: string,
    cleanText: string,
    qualityScore: number,
    crawledAt: string
  ): Promise<RetainedCommonCrawlDocument | null> {
    const textHash = ShardedWriter.computeHash(cleanText);

    // Exact hash deduplication check (fast synchronized check)
    if (this.seenHashes.has(textHash)) {
      this.exactDuplicateHashes++;
      this.docsRejected++;
      return null;
    }
    this.seenHashes.add(textHash);

    const charCount = cleanText.length;
    const words = cleanText.split(/\s+/).filter(Boolean);
    const wordCount = words.length;
    const estimatedTokens = Math.max(1, Math.round(charCount / 4));

    // Acquire write mutex to avoid race conditions with multiple concurrent streaming workers
    return new Promise<RetainedCommonCrawlDocument | null>((resolve, reject) => {
      this.writeMutex = this.writeMutex
        .then(async () => {
          const maxBytes = this.config.maxShardSizeMB * 1024 * 1024;
          if (
            !this.currentWriteStream ||
            this.currentShardDocCount >= this.config.documentsPerShard ||
            this.currentShardBytes >= maxBytes
          ) {
            await this.rotateShard();
          }

          const shardFileName = `cc_shard_${String(this.currentShardIndex).padStart(5, '0')}.jsonl`;
          const docId = `cc-${this.config.crawlId.toLowerCase().replace(/[^a-z0-9]/g, '_')}-${textHash.slice(0, 16)}`;

          const doc: RetainedCommonCrawlDocument = {
            id: docId,
            url,
            title: title || url,
            text: cleanText,
            textHash,
            qualityScore,
            source: 'commoncrawl',
            crawlId: this.config.crawlId,
            metadata: {
              crawledAt,
              charCount,
              wordCount,
              estimatedTokens,
              shardFile: shardFileName,
            },
          };

          const serialized = JSON.stringify(doc) + '\n';
          const docBytes = Buffer.byteLength(serialized, 'utf-8');

          this.currentWriteStream!.write(serialized);
          this.currentShardDocCount++;
          this.currentShardBytes += docBytes;

          this.docsRetained++;
          this.totalChars += charCount;
          this.totalWords += wordCount;
          this.totalTokens += estimatedTokens;
          this.qualityScoreSum += qualityScore;

          resolve(doc);
        })
        .catch((err) => {
          reject(err);
        });
    });
  }

  private async rotateShard(): Promise<void> {
    if (this.currentWriteStream) {
      const oldStream = this.currentWriteStream;
      this.currentWriteStream = null;
      await new Promise<void>((resolve) => oldStream.end(() => resolve()));
      this.currentShardIndex++;
    }

    const shardFileName = `cc_shard_${String(this.currentShardIndex).padStart(5, '0')}.jsonl`;
    const shardFilePath = path.join(this.config.outputDir, shardFileName);

    this.currentWriteStream = createWriteStream(shardFilePath, { flags: 'a', encoding: 'utf-8' });
    this.currentShardDocCount = 0;
    this.currentShardBytes = 0;
  }

  public async close(): Promise<void> {
    await this.writeMutex;
    if (this.currentWriteStream) {
      const stream = this.currentWriteStream;
      this.currentWriteStream = null;
      await new Promise<void>((resolve) => stream.end(() => resolve()));
    }
  }

  public getMetrics(wetFilesProcessed: number, totalWetFiles: number): IngestionMetrics {
    const elapsedSeconds = Math.max(1, Math.floor((Date.now() - this.startTime) / 1000));
    const tokensSec = Math.round(this.totalTokens / elapsedSeconds);
    const tokensHour = Math.round(tokensSec * 3600);
    const avgQuality = this.docsRetained > 0 ? Number((this.qualityScoreSum / this.docsRetained).toFixed(3)) : 0;

    return {
      wetFilesProcessed,
      totalWetFiles,
      warcRecordsScanned: this.warcRecordsScanned,
      docsRetained: this.docsRetained,
      docsRejected: this.docsRejected,
      exactDuplicateHashes: this.exactDuplicateHashes,
      totalChars: this.totalChars,
      totalWords: this.totalWords,
      totalTokens: this.totalTokens,
      avgQualityScore: avgQuality,
      currentThroughputTokensSec: tokensSec,
      currentThroughputTokensHour: tokensHour,
      elapsedSeconds,
      shardsCount: this.currentShardIndex,
    };
  }
}
